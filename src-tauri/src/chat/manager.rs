use std::collections::HashMap;
use std::sync::Arc;

use chrono::Utc;
use serde::Serialize;
use sqlx::SqlitePool;
use tokio::sync::{broadcast, mpsc, oneshot, Mutex as TokioMutex};
use tokio_util::sync::CancellationToken;

use crate::chat::persistence as persist;
use crate::chat::sse::{stream_chat, SseChunk};
use crate::chat::transcript::{TokenCounts, TranscriptWriter};
use crate::engine::{EngineManagerHandle, EngineStatus};
use crate::error::AppError;

// ---------------------------------------------------------------------------
// Public event type
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatEvent {
    UserMessageStored { conv_id: String, seq: u64 },
    AssistantStart { conv_id: String, seq: u64 },
    Token { conv_id: String, seq: u64, delta: String },
    /// A reasoning-model "thinking" delta (llama-server's
    /// `delta.reasoning_content` side-channel, or an inline `<think>` block
    /// extracted post-stream). The UI accumulates these into a collapsible
    /// Thinking block; thinking never enters the persisted assistant body.
    Thinking { conv_id: String, seq: u64, delta: String },
    AssistantDone {
        conv_id: String,
        seq: u64,
        prompt_tokens: u32,
        completion_tokens: u32,
        finish_reason: String,
    },
    /// Entries with `seq >= from_seq` were removed (delete-from-here or the
    /// truncation step of a regenerate). The UI prunes its local list.
    Truncated { conv_id: String, from_seq: u64 },
    Error { conv_id: String, error: String },
}

/// Streamed to the Studio Describe page over its own Channel: one image, one
/// prompt, no conversation and nothing persisted.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DescribeEvent {
    /// The vision model began answering (the image is encoded).
    Started { model_id: String },
    Token { delta: String },
}

/// Most a description may run, so a looping model can't stream forever.
const DESCRIBE_MAX_TOKENS: u32 = 1536;

// ---------------------------------------------------------------------------
// Actor command enum
// ---------------------------------------------------------------------------

pub enum ChatCmd {
    SendMessage {
        conv_id: String,
        content: String,
        /// Validated image paths attached to this user turn.
        images: Vec<String>,
        reply: oneshot::Sender<Result<(), AppError>>,
    },
    /// Describe one image with the loaded vision model. Replies with the
    /// full text once the stream ends; tokens go to `events` as they arrive.
    Describe {
        image: String,
        prompt: String,
        events: tauri::ipc::Channel<DescribeEvent>,
        cancel: CancellationToken,
        reply: oneshot::Sender<Result<String, AppError>>,
    },
    CancelStream {
        conv_id: String,
        reply: oneshot::Sender<Result<(), AppError>>,
    },
    /// Delete every entry with `seq >= from_seq` (delete-from-here).
    TruncateFrom {
        conv_id: String,
        from_seq: u64,
        reply: oneshot::Sender<Result<(), AppError>>,
    },
    /// Re-generate the assistant turn at `seq`: truncate from there, then
    /// stream a fresh reply to the preceding user message.
    Regenerate {
        conv_id: String,
        seq: u64,
        reply: oneshot::Sender<Result<(), AppError>>,
    },
    Subscribe {
        reply: oneshot::Sender<broadcast::Receiver<ChatEvent>>,
    },
}

// ---------------------------------------------------------------------------
// Handle — cloneable, cheaply shared across Tauri commands
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct ChatHandle {
    pub(crate) activity: super::activity::Activity,
    tx: mpsc::Sender<ChatCmd>,
    bcast: broadcast::Sender<ChatEvent>,
    pub subscriber_abort: Arc<TokioMutex<Option<tokio::task::AbortHandle>>>,
    /// Stop switch for the running Describe. Lives on the handle, not in the
    /// actor, because the actor is busy draining that very stream.
    describe_cancel: Arc<std::sync::Mutex<Option<CancellationToken>>>,
}

impl ChatHandle {
    pub async fn send_message(
        &self,
        conv_id: String,
        content: String,
        images: Vec<String>,
    ) -> Result<(), AppError> {
        let images = super::vision::validate_images(&images)?;
        if content.trim().is_empty() && images.is_empty() {
            return Err(AppError::Other("Type a message or attach an image.".into()));
        }
        let (reply, recv) = oneshot::channel();
        self.tx
            .send(ChatCmd::SendMessage { conv_id, content, images, reply })
            .await
            .map_err(|_| AppError::Other("chat actor unavailable".into()))?;
        recv.await
            .map_err(|_| AppError::Other("chat actor dropped reply".into()))?
    }

    pub async fn cancel_stream(&self, conv_id: String) -> Result<(), AppError> {
        let (reply, recv) = oneshot::channel();
        self.tx
            .send(ChatCmd::CancelStream { conv_id, reply })
            .await
            .map_err(|_| AppError::Other("chat actor unavailable".into()))?;
        recv.await
            .map_err(|_| AppError::Other("chat actor dropped reply".into()))?
    }

    pub async fn truncate_from(&self, conv_id: String, from_seq: u64) -> Result<(), AppError> {
        let (reply, recv) = oneshot::channel();
        self.tx
            .send(ChatCmd::TruncateFrom { conv_id, from_seq, reply })
            .await
            .map_err(|_| AppError::Other("chat actor unavailable".into()))?;
        recv.await
            .map_err(|_| AppError::Other("chat actor dropped reply".into()))?
    }

    pub async fn regenerate(&self, conv_id: String, seq: u64) -> Result<(), AppError> {
        let (reply, recv) = oneshot::channel();
        self.tx
            .send(ChatCmd::Regenerate { conv_id, seq, reply })
            .await
            .map_err(|_| AppError::Other("chat actor unavailable".into()))?;
        recv.await
            .map_err(|_| AppError::Other("chat actor dropped reply".into()))?
    }

    /// Describe `image` with the loaded vision model, streaming to `events`.
    /// A new Describe stops the previous one.
    pub async fn describe(
        &self,
        image: String,
        prompt: String,
        events: tauri::ipc::Channel<DescribeEvent>,
    ) -> Result<String, AppError> {
        let image = super::vision::validate_images(std::slice::from_ref(&image))?.remove(0);
        let cancel = CancellationToken::new();
        if let Some(prev) = self.describe_slot().replace(cancel.clone()) {
            prev.cancel();
        }
        // A finished token left in the slot is harmless: cancelling it is a no-op.
        let (reply, recv) = oneshot::channel();
        self.tx
            .send(ChatCmd::Describe { image, prompt, events, cancel, reply })
            .await
            .map_err(|_| AppError::Other("chat actor unavailable".into()))?;
        recv.await
            .map_err(|_| AppError::Other("chat actor dropped reply".into()))?
    }

    /// Stop the running Describe, if any. Its partial text is kept.
    pub fn cancel_describe(&self) {
        if let Some(t) = self.describe_slot().take() {
            t.cancel();
        }
    }

    fn describe_slot(&self) -> std::sync::MutexGuard<'_, Option<CancellationToken>> {
        self.describe_cancel.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub async fn subscribe(&self) -> broadcast::Receiver<ChatEvent> {
        let (reply, recv) = oneshot::channel();
        let _ = self.tx.send(ChatCmd::Subscribe { reply }).await;
        recv.await.unwrap_or_else(|_| self.bcast.subscribe())
    }
}

// ---------------------------------------------------------------------------
// Per-conversation state (private to actor)
// ---------------------------------------------------------------------------

struct ActiveConversation {
    writer: TranscriptWriter,
    current_cancel: Option<CancellationToken>,
}

// ---------------------------------------------------------------------------
// Actor start
// ---------------------------------------------------------------------------

pub fn start(
    pool: SqlitePool,
    http: reqwest::Client,
    engine: EngineManagerHandle,
) -> ChatHandle {
    let (tx, mut rx) = mpsc::channel::<ChatCmd>(32);
    // 256-slot broadcast — tokens are high-volume but small; lagging receivers
    // are simply dropped (broadcast::error::RecvError::Lagged).
    let (bcast_tx, _) = broadcast::channel::<ChatEvent>(256);

    let (activity_writer, activity) = super::activity::channel();
    let handle = ChatHandle {
        activity,
        tx: tx.clone(),
        bcast: bcast_tx.clone(),
        subscriber_abort: Arc::new(TokioMutex::new(None)),
        describe_cancel: Arc::new(std::sync::Mutex::new(None)),
    };

    let bcast_tx_loop = bcast_tx.clone();

    tauri::async_runtime::spawn(async move {
        let mut active: HashMap<String, ActiveConversation> = HashMap::new();

        while let Some(cmd) = rx.recv().await {
            match cmd {
                // -------------------------------------------------------
                ChatCmd::Subscribe { reply } => {
                    let _ = reply.send(bcast_tx_loop.subscribe());
                }

                // -------------------------------------------------------
                ChatCmd::CancelStream { conv_id, reply } => {
                    if let Some(conv) = active.get_mut(&conv_id) {
                        if let Some(tok) = conv.current_cancel.take() {
                            tok.cancel();
                        }
                    }
                    let _ = reply.send(Ok(()));
                }

                // -------------------------------------------------------
                ChatCmd::SendMessage { conv_id, content, images, reply } => {
                    let _reservation = activity_writer.reserve().await;
                    // 1. Engine must be in Ready state
                    let (model_id, port, launcher) = match engine.status().await {
                        EngineStatus::Ready { model_id, port, launcher, .. } => (model_id, port, launcher),
                        _ => {
                            let err = AppError::ChatNotReady;
                            let _ = bcast_tx_loop.send(ChatEvent::Error {
                                conv_id: conv_id.clone(),
                                error: err.to_string(),
                            });
                            let _ = reply.send(Err(err));
                            continue;
                        }
                    };
                    // 1b. Images need a model that can see them; refuse before
                    // storing a turn the model would only describe as missing.
                    let sees_images =
                        super::vision::model_reads_images(&pool, &model_id, launcher).await;
                    if !images.is_empty() && !sees_images {
                        let _ = reply.send(Err(AppError::Other(super::vision::NOT_VISION.into())));
                        continue;
                    }

                    // 2. Cancel any in-flight stream on this conversation
                    if let Some(conv) = active.get_mut(&conv_id) {
                        if let Some(tok) = conv.current_cancel.take() {
                            tok.cancel();
                        }
                    }

                    // 3. Validate conversation exists in DB and compute writer path
                    let writer_path = match persist::get_conversation(&pool, &conv_id).await {
                        Ok(Some(_)) => {
                            crate::config::transcripts_dir()
                                .join(format!("{}.jsonl", conv_id))
                        }
                        Ok(None) => {
                            let err = AppError::ConversationNotFound(conv_id.clone());
                            let _ = bcast_tx_loop.send(ChatEvent::Error {
                                conv_id: conv_id.clone(),
                                error: err.to_string(),
                            });
                            let _ = reply.send(Err(err));
                            continue;
                        }
                        Err(e) => {
                            let _ = bcast_tx_loop.send(ChatEvent::Error {
                                conv_id: conv_id.clone(),
                                error: e.to_string(),
                            });
                            let _ = reply.send(Err(e));
                            continue;
                        }
                    };

                    // 4. Open writer if not already tracked
                    if !active.contains_key(&conv_id) {
                        match TranscriptWriter::open_or_create(writer_path.clone()).await {
                            Ok(w) => {
                                active.insert(
                                    conv_id.clone(),
                                    ActiveConversation { writer: w, current_cancel: None },
                                );
                            }
                            Err(e) => {
                                let _ = bcast_tx_loop.send(ChatEvent::Error {
                                    conv_id: conv_id.clone(),
                                    error: e.to_string(),
                                });
                                let _ = reply.send(Err(e));
                                continue;
                            }
                        }
                    }

                    // 5. Append user message — borrow conv_entry, then release
                    let user_seq = {
                        let conv_entry = active.get_mut(&conv_id).unwrap();
                        let now = Utc::now().timestamp();
                        match persist::append_message_with_images(
                            &pool,
                            &mut conv_entry.writer,
                            &conv_id,
                            "user",
                            &content,
                            now,
                            None,
                            None,
                            &images,
                        )
                        .await
                        {
                            Ok((m, _)) => m.seq,
                            Err(e) => {
                                let _ = bcast_tx_loop.send(ChatEvent::Error {
                                    conv_id: conv_id.clone(),
                                    error: e.to_string(),
                                });
                                let _ = reply.send(Err(e));
                                continue;
                            }
                        }
                    };
                    // conv_entry borrow released here

                    let _ = bcast_tx_loop.send(ChatEvent::UserMessageStored {
                        conv_id: conv_id.clone(),
                        seq: user_seq,
                    });

                    // 6. Fire-and-forget title derivation on first message
                    {
                        let pool_title = pool.clone();
                        let conv_id_t = conv_id.clone();
                        let seed = if content.trim().is_empty() {
                            "Image".to_string()
                        } else {
                            content.clone()
                        };
                        tokio::spawn(async move {
                            let _ =
                                persist::derive_and_set_title(&pool_title, &conv_id_t, &seed)
                                    .await;
                        });
                    }

                    // Reply immediately — events flow via broadcast.
                    let _ = reply.send(Ok(()));

                    // 7. Stream the assistant turn.
                    activity_writer.during(&model_id, stream_turn(
                        &pool,
                        &http,
                        &bcast_tx_loop,
                        &mut active,
                        &conv_id,
                        &model_id,
                        port,
                        sees_images,
                    ))
                    .await;
                }

                // -------------------------------------------------------
                ChatCmd::TruncateFrom { conv_id, from_seq, reply } => {
                    // Drop the open writer (its cached seq / byte cursor go
                    // stale) and cancel any in-flight stream first.
                    if let Some(mut conv) = active.remove(&conv_id) {
                        if let Some(tok) = conv.current_cancel.take() {
                            tok.cancel();
                        }
                    }
                    match persist::truncate_from(&pool, &conv_id, from_seq).await {
                        Ok(()) => {
                            let _ = bcast_tx_loop.send(ChatEvent::Truncated {
                                conv_id: conv_id.clone(),
                                from_seq,
                            });
                            let _ = reply.send(Ok(()));
                        }
                        Err(e) => {
                            let _ = reply.send(Err(e));
                        }
                    }
                }

                // -------------------------------------------------------
                ChatCmd::Regenerate { conv_id, seq, reply } => {
                    let _reservation = activity_writer.reserve().await;
                    let (model_id, port, launcher) = match engine.status().await {
                        EngineStatus::Ready { model_id, port, launcher, .. } => (model_id, port, launcher),
                        _ => {
                            let _ = reply.send(Err(AppError::ChatNotReady));
                            continue;
                        }
                    };

                    if let Some(mut conv) = active.remove(&conv_id) {
                        if let Some(tok) = conv.current_cancel.take() {
                            tok.cancel();
                        }
                    }
                    if let Err(e) = persist::truncate_from(&pool, &conv_id, seq).await {
                        let _ = reply.send(Err(e));
                        continue;
                    }
                    let _ = bcast_tx_loop.send(ChatEvent::Truncated {
                        conv_id: conv_id.clone(),
                        from_seq: seq,
                    });

                    // Reopen the writer over the truncated file.
                    let writer_path =
                        crate::config::transcripts_dir().join(format!("{conv_id}.jsonl"));
                    match TranscriptWriter::open_or_create(writer_path).await {
                        Ok(w) => {
                            active.insert(
                                conv_id.clone(),
                                ActiveConversation { writer: w, current_cancel: None },
                            );
                        }
                        Err(e) => {
                            let _ = reply.send(Err(e));
                            continue;
                        }
                    }

                    let _ = reply.send(Ok(()));
                    let sees_images =
                        super::vision::model_reads_images(&pool, &model_id, launcher).await;
                    activity_writer.during(&model_id, stream_turn(
                        &pool,
                        &http,
                        &bcast_tx_loop,
                        &mut active,
                        &conv_id,
                        &model_id,
                        port,
                        sees_images,
                    ))
                    .await;
                }

                // -------------------------------------------------------
                ChatCmd::Describe { image, prompt, events, cancel, reply } => {
                    let _reservation = activity_writer.reserve().await;
                    let (model_id, port, launcher) = match engine.status().await {
                        EngineStatus::Ready { model_id, port, launcher, .. } => (model_id, port, launcher),
                        _ => {
                            let _ = reply.send(Err(AppError::Other(
                                "Load a vision model first.".into(),
                            )));
                            continue;
                        }
                    };
                    if !super::vision::model_reads_images(&pool, &model_id, launcher).await {
                        let _ = reply.send(Err(AppError::Other(super::vision::NOT_VISION.into())));
                        continue;
                    }
                    let out = activity_writer
                        .during(&model_id, describe_image(&http, &events, &model_id, port, &image, &prompt, cancel))
                        .await;
                    let _ = reply.send(out);
                }
            }
        }
    });

    handle
}

/// Prompt used when the Describe page's prompt box is empty.
pub const DEFAULT_DESCRIBE_PROMPT: &str = "Describe this image in detail.";

/// Stream one description of `image` from the vision model on `port`.
/// Returns the prose (thinking stripped); on Stop, the text so far.
async fn describe_image(
    http: &reqwest::Client,
    events: &tauri::ipc::Channel<DescribeEvent>,
    model_id: &str,
    port: u16,
    image: &str,
    prompt: &str,
    cancel: CancellationToken,
) -> Result<String, AppError> {
    let prompt = if prompt.trim().is_empty() { DEFAULT_DESCRIBE_PROMPT } else { prompt.trim() };
    let content = super::vision::message_content(prompt, &[image.to_string()], true).await;
    if !content.is_array() || content.as_array().is_some_and(|parts| parts.len() < 2) {
        return Err(AppError::Other("Can't use that image: the file can't be read".into()));
    }
    let body = serde_json::json!({
        "model": model_id,
        "messages": [{ "role": "user", "content": content }],
        "stream": true,
        "max_tokens": DESCRIBE_MAX_TOKENS,
        // Low temperature: a description should be faithful, not creative.
        "temperature": 0.2,
    });
    let _ = events.send(DescribeEvent::Started { model_id: model_id.to_string() });
    let mut rx = stream_chat(http.clone(), port, body, cancel.clone());
    let mut text = String::new();
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Ok(SseChunk::Delta(d)) => {
                text.push_str(&d);
                let _ = events.send(DescribeEvent::Token { delta: d });
            }
            Ok(SseChunk::Done) => break,
            // Thinking, usage and finish reason aren't shown here.
            Ok(_) => {}
            Err(_) if cancel.is_cancelled() => break,
            Err(e) if text.is_empty() => return Err(e),
            // A transport error mid-stream keeps what arrived.
            Err(_) => break,
        }
    }
    if text.contains("<think>") {
        text = super::reasoning::extract_thinking(&text).0.trim().to_string();
    }
    Ok(text)
}

/// Stream one assistant turn for a conversation whose transcript already ends
/// with a user message — shared by `SendMessage` and `Regenerate`. The caller
/// has already replied Ok to its oneshot; pre-stream failures surface as
/// `ChatEvent::Error` broadcasts, the same path stream errors take. Requires
/// an `active` entry for `conv_id` (SendMessage opens one, Regenerate reopens
/// after truncating).
#[allow(clippy::too_many_arguments)]
async fn stream_turn(
    pool: &SqlitePool,
    http: &reqwest::Client,
    bcast: &broadcast::Sender<ChatEvent>,
    active: &mut HashMap<String, ActiveConversation>,
    conv_id: &str,
    model_id: &str,
    port: u16,
    // The served model can read images (`vision::model_reads_images`).
    sees_images: bool,
) {
    // Load full conversation history for the request.
    let history = match persist::load_conversation_messages(pool, conv_id).await {
        Ok(h) => h,
        Err(e) => {
            let _ = bcast.send(ChatEvent::Error {
                conv_id: conv_id.to_string(),
                error: e.to_string(),
            });
            return;
        }
    };
    let Some(last) = history.last() else {
        let _ = bcast.send(ChatEvent::Error {
            conv_id: conv_id.to_string(),
            error: "conversation is empty".into(),
        });
        return;
    };
    let assistant_seq = last.seq + 1;

    // Per-conversation settings (falls back to global defaults, then struct
    // defaults).
    let settings = crate::chat::settings::effective(pool, conv_id).await;

    // Prepend the system prompt (if any) as a system message.
    let mut messages_json: Vec<serde_json::Value> = Vec::with_capacity(history.len() + 1);
    if let Some(sp) = settings.system_prompt.as_deref() {
        if !sp.trim().is_empty() {
            messages_json.push(serde_json::json!({ "role": "system", "content": sp }));
        }
    }
    // Earlier turns' images go to the model only if it can see them; after a
    // switch to a text-only model they become a short note instead.
    for m in &history {
        let content = super::vision::message_content(&m.content, &m.images, sees_images).await;
        messages_json.push(serde_json::json!({ "role": m.role, "content": content }));
    }
    // Build request body with the full sampling parameter set.
    let mut body = serde_json::json!({
        "model": model_id,
        "messages": messages_json,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    settings.sampling.apply_to_body(&mut body);

    let _ = bcast.send(ChatEvent::AssistantStart {
        conv_id: conv_id.to_string(),
        seq: assistant_seq,
    });

    // Install cancellation token in the active map, then release the borrow.
    let cancel = CancellationToken::new();
    {
        let conv_entry = active.get_mut(conv_id).unwrap();
        conv_entry.current_cancel = Some(cancel.clone());
    }

    // Drain SSE stream — no active borrow held across awaits.
    let mut stream_rx = stream_chat(http.clone(), port, body, cancel.clone());
    let mut accumulator = String::new();
    let mut prompt_tokens: u32 = 0;
    let mut completion_tokens: u32 = 0;
    let mut finish_reason: String = "stop".into();
    let mut transport_error: Option<AppError> = None;

    while let Some(chunk_res) = stream_rx.recv().await {
        match chunk_res {
            Ok(SseChunk::Delta(d)) => {
                accumulator.push_str(&d);
                let _ = bcast.send(ChatEvent::Token {
                    conv_id: conv_id.to_string(),
                    seq: assistant_seq,
                    delta: d,
                });
            }
            Ok(SseChunk::Reasoning(d)) => {
                // Thinking streams separately and never joins the
                // accumulator — the persisted assistant body stays prose.
                let _ = bcast.send(ChatEvent::Thinking {
                    conv_id: conv_id.to_string(),
                    seq: assistant_seq,
                    delta: d,
                });
            }
            Ok(SseChunk::Usage { prompt, completion }) => {
                prompt_tokens = prompt;
                completion_tokens = completion;
            }
            Ok(SseChunk::FinishReason(fr)) => {
                finish_reason = fr;
            }
            Ok(SseChunk::Done) => break,
            Err(e) => {
                transport_error = Some(e);
                break;
            }
        }
    }

    // If the cancel token fired, record it in finish_reason.
    if cancel.is_cancelled() {
        finish_reason = "cancelled".into();
    }

    // Fallback for models/templates whose thinking arrived inline as
    // `<think>…</think>` content (llama-server only splits reasoning for
    // templates it recognizes): route it into the Thinking event stream and
    // keep the persisted assistant body prose-only.
    if accumulator.contains("<think>") {
        let (rest, thinking) = super::reasoning::extract_thinking(&accumulator);
        if let Some(t) = thinking {
            let _ = bcast.send(ChatEvent::Thinking {
                conv_id: conv_id.to_string(),
                seq: assistant_seq,
                delta: t,
            });
            accumulator = rest.trim().to_string();
        }
    }

    // Persist the assistant turn (or partial, on cancel/error with content).
    if transport_error.is_some() && accumulator.is_empty() {
        // True transport error before any tokens — surface, skip persist.
        let e = transport_error.unwrap();
        let _ = bcast.send(ChatEvent::Error {
            conv_id: conv_id.to_string(),
            error: e.to_string(),
        });
    } else {
        let conv_entry = active.get_mut(conv_id).unwrap();
        let tokens = if prompt_tokens > 0 || completion_tokens > 0 {
            Some(TokenCounts { prompt: prompt_tokens, completion: completion_tokens })
        } else {
            None
        };
        let now = Utc::now().timestamp();
        match persist::append_message(
            pool,
            &mut conv_entry.writer,
            conv_id,
            "assistant",
            &accumulator,
            now,
            tokens,
            Some(finish_reason.clone()),
        )
        .await
        {
            Ok(_) => {
                let _ = bcast.send(ChatEvent::AssistantDone {
                    conv_id: conv_id.to_string(),
                    seq: assistant_seq,
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: finish_reason.clone(),
                });
            }
            Err(e) => {
                let _ = bcast.send(ChatEvent::Error {
                    conv_id: conv_id.to_string(),
                    error: e.to_string(),
                });
            }
        }

        // Clear cancel slot.
        conv_entry.current_cancel = None;
    }
}
