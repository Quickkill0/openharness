//! Images in chat and Describe: which files a vision model may read, and how
//! they reach llama-server (OpenAI `image_url` content parts with base64 data
//! URLs; llama-server decodes them with its bundled image loader).

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sqlx::SqlitePool;

use crate::error::AppError;

/// Most images one message may carry. Each costs hundreds to thousands of
/// context tokens once encoded.
pub const MAX_IMAGES_PER_MESSAGE: usize = 4;

/// Formats llama-server's image loader decodes. WebP needs an ffmpeg build the
/// pinned release doesn't have, so the UI converts WebP to PNG before upload.
const VISION_EXTS: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("bmp", "image/bmp"),
    ("gif", "image/gif"),
];

/// Largest image file sent to the model (base64 grows it by a third).
const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;

pub const NOT_VISION: &str = "The loaded model can't read images. Load a chat model whose repo includes a vision projector (an mmproj file), such as Gemma 3 or Qwen2.5-VL, and install the projector too.";

fn mime_for(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    VISION_EXTS.iter().find(|(e, _)| *e == ext).map(|(_, m)| *m)
}

/// Check that `raw` names an image under `root` (the assets dir) that a vision
/// model can read, and return its canonical path. Keeps the webview from
/// pointing the backend at arbitrary files.
pub fn validate_image_in(root: &Path, raw: &str) -> Result<PathBuf, AppError> {
    let bad = |why: &str| AppError::Other(format!("Can't use that image: {why}"));
    let path = std::fs::canonicalize(raw).map_err(|_| bad("the file is missing"))?;
    let root = std::fs::canonicalize(root).map_err(|_| bad("the assets folder is missing"))?;
    if !path.starts_with(&root) {
        return Err(bad("it isn't in OpenHarness's assets folder"));
    }
    if mime_for(&path).is_none() {
        return Err(bad("use a PNG, JPEG, BMP or GIF image"));
    }
    let len = std::fs::metadata(&path).map_err(|_| bad("the file can't be read"))?.len();
    if len == 0 {
        return Err(bad("the file is empty"));
    }
    if len > MAX_IMAGE_BYTES {
        return Err(bad("it is over 20 MB"));
    }
    Ok(path)
}

/// `validate_image_in` against the live assets dir, for a whole message.
/// Returns the paths as given: canonical Windows paths carry a `\\?\` prefix
/// the webview's file URLs don't understand.
pub fn validate_images(raw: &[String]) -> Result<Vec<String>, AppError> {
    if raw.len() > MAX_IMAGES_PER_MESSAGE {
        return Err(AppError::Other(format!(
            "Attach at most {MAX_IMAGES_PER_MESSAGE} images to one message."
        )));
    }
    let root = crate::config::assets_dir();
    raw.iter().map(|p| validate_image_in(&root, p).map(|_| p.clone())).collect()
}

/// An `image_url` content part for `path`, or None when it can't be read now
/// (deleted from the library since it was attached).
async fn image_part(path: &str) -> Option<Value> {
    use base64::Engine as _;
    let mime = mime_for(Path::new(path))?;
    let bytes = tokio::fs::read(path).await.ok()?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_IMAGE_BYTES {
        return None;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Some(json!({ "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }))
}

/// The OpenAI `content` for one message. Plain text stays a string; images
/// become content parts when the loaded model can read them, and a short note
/// otherwise, so a conversation keeps working after switching to a text-only
/// model (llama-server rejects image parts without a projector).
pub async fn message_content(text: &str, images: &[String], vision: bool) -> Value {
    if images.is_empty() {
        return Value::String(text.to_string());
    }
    if !vision {
        let note = if images.len() == 1 {
            "[An image was attached here; the current model can't see images.]".to_string()
        } else {
            format!("[{} images were attached here; the current model can't see images.]", images.len())
        };
        return Value::String(if text.is_empty() { note } else { format!("{text}\n\n{note}") });
    }
    let mut parts = Vec::with_capacity(images.len() + 1);
    let mut missing = 0usize;
    for p in images {
        match image_part(p).await {
            Some(part) => parts.push(part),
            None => missing += 1,
        }
    }
    let mut text = text.to_string();
    if missing > 0 {
        let note = format!("[{missing} attached image(s) are no longer available.]");
        text = if text.is_empty() { note } else { format!("{text}\n\n{note}") };
    }
    if !text.is_empty() {
        parts.insert(0, json!({ "type": "text", "text": text }));
    }
    Value::Array(parts)
}

/// Whether the served model can read images: it has a paired projector and
/// llama-server launched it (the native engine has no image encoder, so the
/// projector is left off there).
pub async fn model_reads_images(
    pool: &SqlitePool,
    model_id: &str,
    launcher: crate::planner::EngineKind,
) -> bool {
    launcher_takes_images(launcher)
        && matches!(
            crate::models::registry::get_by_id(pool, model_id).await,
            Ok(Some(m)) if m.caps.vision
        )
}

fn launcher_takes_images(launcher: crate::planner::EngineKind) -> bool {
    launcher != crate::planner::EngineKind::SsdStream
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write(dir: &Path, name: &str, bytes: &[u8]) -> String {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn only_readable_images_inside_the_assets_dir_pass() {
        let root = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ok = write(root.path(), "a.png", b"png");
        assert!(validate_image_in(root.path(), &ok).is_ok());
        // Same file type, wrong folder.
        let stray = write(outside.path(), "b.png", b"png");
        assert!(validate_image_in(root.path(), &stray).is_err());
        // `..` can't climb out either: canonicalisation resolves it first.
        let sneaky = root.path().join("..").join(Path::new(&stray).file_name().unwrap());
        assert!(validate_image_in(root.path(), &sneaky.to_string_lossy()).is_err());
        // WebP and non-images are refused; so are empty files.
        let webp = write(root.path(), "c.webp", b"webp");
        assert!(validate_image_in(root.path(), &webp).is_err());
        let txt = write(root.path(), "d.txt", b"hi");
        assert!(validate_image_in(root.path(), &txt).is_err());
        let empty = write(root.path(), "e.jpg", b"");
        assert!(validate_image_in(root.path(), &empty).is_err());
        assert!(validate_image_in(root.path(), &root.path().join("missing.png").to_string_lossy()).is_err());
    }

    #[test]
    fn only_llama_server_loads_take_images() {
        use crate::planner::EngineKind;
        assert!(launcher_takes_images(EngineKind::LlamaServer));
        assert!(!launcher_takes_images(EngineKind::SsdStream));
    }

    #[tokio::test]
    async fn content_parts_follow_what_the_model_can_see() {
        let dir = TempDir::new().unwrap();
        let png = write(dir.path(), "cat.png", &[0x89, b'P', b'N', b'G']);
        // Text-only messages are unchanged.
        assert_eq!(message_content("hi", &[], true).await, json!("hi"));
        // A vision model gets text first, then a data URL per image.
        let v = message_content("what is this?", std::slice::from_ref(&png), true).await;
        assert_eq!(v[0], json!({ "type": "text", "text": "what is this?" }));
        assert_eq!(v[1]["type"], "image_url");
        assert!(v[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,iVBO"));
        // An image alone needs no text part.
        let v = message_content("", std::slice::from_ref(&png), true).await;
        assert_eq!(v.as_array().unwrap().len(), 1);
        // A text-only model gets a note instead of a part it would reject.
        let v = message_content("what is this?", std::slice::from_ref(&png), false).await;
        assert!(v.as_str().unwrap().starts_with("what is this?\n\n[An image was attached"));
        // A deleted image becomes a note; the turn still goes through.
        let gone = dir.path().join("gone.png").to_string_lossy().into_owned();
        let v = message_content("and this?", &[gone], true).await;
        assert_eq!(v.as_array().unwrap().len(), 1);
        assert!(v[0]["text"].as_str().unwrap().contains("no longer available"));
    }
}
