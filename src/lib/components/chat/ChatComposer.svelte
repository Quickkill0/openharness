<script lang="ts">
	/**
	 * Chat composer (Workbench) — a ruled card pinned to the bottom of the
	 * transcript: auto-growing textarea, then a bar with the voice-input mic,
	 * a plain-language hint, and Send / Stop. The model picker lives in the
	 * chat header.
	 *
	 * When the loaded model reads images (`canAttach`), the paperclip, paste
	 * and drop attach up to four; they are saved under the assets dir and sent
	 * with the message as paths.
	 *
	 * With no engine installed the composer shows an inline install banner
	 * (InstallWizard) instead of a blocking gate page.
	 */
	import Spinner from '$lib/components/ui/Spinner.svelte';
	import Icon from '$lib/components/shell/Icon.svelte';
	import InstallWizard from '$lib/components/engine/InstallWizard.svelte';
	import { engineStore } from '$lib/stores/engine.svelte';
	import { chatStore, cancelStream } from '$lib/stores/chat.svelte';
	import { voiceStore, startRecording, stopAndTranscribe } from '$lib/stores/voice.svelte';
	import { composerHint, composerPlaceholder } from './chatMeta';
	import { fileSrc } from '$lib/ipc/backend';
	import { IMAGE_ACCEPT, imageFilesFrom, saveImageFile } from '$lib/imageUpload';
	import { addToast } from '$lib/stores/toasts.svelte';

	interface Props {
		/** Sends the trimmed message and its images — the page creates a conversation if needed. */
		onsend: (text: string, images: string[]) => void | Promise<void>;
		/** Display name of the loaded chat model, for the placeholder. */
		modelName?: string | null;
		/** The loaded model can read images. */
		canAttach?: boolean;
		autofocus?: boolean;
	}

	let { onsend, modelName = null, canAttach = false, autofocus = false }: Props = $props();

	/** Matches the backend's per-message limit. */
	const MAX_IMAGES = 4;

	let text = $state('');
	let images = $state<string[]>([]);
	let attaching = $state(0);
	let dragging = $state(false);
	let fileEl = $state<HTMLInputElement | null>(null);
	let isComposing = false;
	let wizardOpen = $state(false);
	let textareaEl = $state<HTMLTextAreaElement | null>(null);

	const phase = $derived(engineStore.phase);
	/** Some text engine can run models here (llama.cpp or the native engine). */
	const installed = $derived(engineStore.hasTextEngine);
	const ready = $derived(engineStore.isReady);
	const hasModel = $derived(engineStore.currentModelId !== null);
	const streaming = $derived(chatStore.streaming);
	const recording = $derived(voiceStore.recording);
	const transcribing = $derived(voiceStore.transcribing);
	const voiceError = $derived(voiceStore.error);
	const sttAvailable = $derived(voiceStore.sttAvailable);

	/** Images are attached but the loaded model (since swapped) can't read them. */
	const blindImages = $derived(images.length > 0 && !canAttach);
	const canSend = $derived(
		ready &&
			hasModel &&
			(text.trim().length > 0 || images.length > 0) &&
			!streaming &&
			attaching === 0 &&
			!blindImages,
	);

	const placeholder = $derived(composerPlaceholder({ installed, phase, hasModel, modelName }));
	const hint = $derived(
		blindImages
			? { text: "The loaded model can't read images. Remove them or load a vision model.", tone: 'err' as const }
			: composerHint({ recording, transcribing, voiceError }),
	);

	// Auto-grow the textarea with content, capped at ~8 lines.
	$effect(() => {
		void text;
		const el = textareaEl;
		if (!el) return;
		el.style.height = 'auto';
		el.style.height = `${Math.min(Math.max(el.scrollHeight, 44), 168)}px`;
	});

	$effect(() => {
		if (autofocus) textareaEl?.focus();
	});

	// The wizard reports progress through engine status — close it once the
	// install kicks off or the engine comes back ready.
	$effect(() => {
		if (phase === 'ready' || phase === 'installing' || phase === 'loading') {
			wizardOpen = false;
		}
	});

	async function handleSend() {
		if (!canSend) return;
		const t = text.trim();
		const imgs = images;
		text = '';
		images = [];
		try {
			await onsend(t, imgs);
		} catch {
			// Send never reached the backend (e.g. conversation create failed) —
			// give the user their message back instead of losing it.
			if (!text.trim()) text = t;
			if (images.length === 0) images = imgs;
		}
	}

	async function attach(files: File[]) {
		if (!canAttach || files.length === 0) return;
		const room = MAX_IMAGES - images.length - attaching;
		if (room <= 0) {
			addToast(`Attach at most ${MAX_IMAGES} images to one message.`, 'error');
			return;
		}
		if (files.length > room) addToast(`Only the first ${room} image(s) were attached (${MAX_IMAGES} per message).`, 'info');
		for (const file of files.slice(0, room)) {
			attaching++;
			try {
				const path = await saveImageFile(file, { forVision: true });
				images = [...images, path];
			} catch (e) {
				addToast(`Couldn't attach that image: ${e instanceof Error ? e.message : e}`, 'error');
			} finally {
				attaching--;
			}
		}
	}

	const CANT_ATTACH = "The loaded model can't read images. Load a vision model (a chat model with its mmproj file) to attach them; if you just installed its mmproj, pick the model again to reload it.";

	function handlePaste(e: ClipboardEvent) {
		const files = imageFilesFrom(e.clipboardData);
		if (files.length === 0) return;
		e.preventDefault();
		if (!canAttach) {
			addToast(CANT_ATTACH, 'info');
			return;
		}
		void attach(files);
	}

	function handleDrop(e: DragEvent) {
		dragging = false;
		const files = imageFilesFrom(e.dataTransfer);
		if (files.length === 0) return;
		e.preventDefault();
		if (!canAttach) {
			addToast(CANT_ATTACH, 'info');
			return;
		}
		void attach(files);
	}

	function handleKeydown(e: KeyboardEvent) {
		if (e.key === 'Enter' && !e.shiftKey && !isComposing) {
			e.preventDefault();
			void handleSend();
		}
	}

	async function handleMic() {
		if (transcribing) return;
		if (!recording) {
			await startRecording();
			return;
		}
		const transcript = await stopAndTranscribe();
		if (transcript) {
			text = text.trim() ? `${text.trim()} ${transcript}` : transcript;
			textareaEl?.focus();
		}
	}
</script>

<div class="w-full">
	{#if !installed || phase === 'installing'}
		<div class="wb-banner warn mb-2 flex items-center justify-between gap-3">
			{#if phase === 'installing'}
				<span class="flex items-center gap-2">
					<Spinner size="sm" />
					Installing the llama.cpp engine. This is a one-time download.
				</span>
			{:else}
				<span>No engine can run models here yet. Install llama.cpp, or see <a class="link" href="/settings/engines">Settings, Engines</a> for the native engine.</span>
				<button type="button" class="wb-btn sm" onclick={() => (wizardOpen = true)}>Install llama.cpp</button>
			{/if}
		</div>
		<InstallWizard bind:open={wizardOpen} />
	{/if}

	<div
		class="composer {dragging ? 'over' : ''}"
		role="group"
		aria-label="Message composer"
		ondragover={(e) => {
			if (!canAttach || !e.dataTransfer?.types.includes('Files')) return;
			e.preventDefault();
			dragging = true;
		}}
		ondragleave={(e) => {
			if (!(e.currentTarget as HTMLElement).contains(e.relatedTarget as Node | null)) dragging = false;
		}}
		ondrop={handleDrop}
	>
		{#if images.length > 0 || attaching > 0}
			<ul class="thumbs" aria-label="Attached images">
				{#each images as img, i (img)}
					<li>
						<img src={fileSrc(img)} alt="Attachment {i + 1}" />
						<button
							type="button"
							class="rm"
							onclick={() => (images = images.filter((p) => p !== img))}
							aria-label="Remove attachment {i + 1}"
							title="Remove"
						>
							<Icon name="x" size={11} />
						</button>
					</li>
				{/each}
				{#each { length: attaching } as _, i (i)}
					<li class="pending" aria-label="Adding an image"><Spinner size="sm" /></li>
				{/each}
			</ul>
		{/if}
		<textarea
			bind:this={textareaEl}
			bind:value={text}
			rows="2"
			{placeholder}
			aria-label="Message"
			onkeydown={handleKeydown}
			onpaste={handlePaste}
			oncompositionstart={() => (isComposing = true)}
			oncompositionend={() => (isComposing = false)}
		></textarea>

		<div class="bar">
			<button
				type="button"
				class="wb-icon-btn {recording ? 'rec' : ''}"
				onclick={handleMic}
				disabled={transcribing || !sttAvailable}
				aria-label={recording ? 'Stop and transcribe' : 'Speak your message'}
				title={!sttAvailable ? voiceStore.sttHint : recording ? 'Stop and transcribe' : 'Speak your message'}
			>
				{#if transcribing}
					<Spinner size="sm" />
				{:else}
					<Icon name="mic" size={15} />
				{/if}
			</button>
			{#if canAttach}
				<button
					type="button"
					class="wb-icon-btn"
					onclick={() => fileEl?.click()}
					disabled={images.length + attaching >= MAX_IMAGES}
					aria-label="Attach images"
					title={images.length + attaching >= MAX_IMAGES
						? `At most ${MAX_IMAGES} images per message`
						: 'Attach images (or paste / drop them)'}
				>
					<Icon name="paperclip" size={15} />
				</button>
				<input
					bind:this={fileEl}
					type="file"
					accept={IMAGE_ACCEPT}
					multiple
					class="sr-only"
					tabindex="-1"
					aria-hidden="true"
					onchange={(e) => {
						void attach([...(e.currentTarget.files ?? [])]);
						e.currentTarget.value = '';
					}}
				/>
			{/if}
			<span class="hint {hint.tone}" aria-live="polite">{hint.text}</span>
			<span class="flex-1"></span>
			{#if streaming}
				<button type="button" class="wb-btn sm" onclick={cancelStream}>
					<Icon name="stop" size={12} />Stop
				</button>
			{:else}
				<button type="button" class="wb-btn sm primary" onclick={handleSend} disabled={!canSend}>
					<Icon name="send" size={12} />Send
				</button>
			{/if}
		</div>
	</div>
</div>

<style>
	.composer {
		border-radius: 14px;
		border: 1px solid var(--border);
		background: var(--surface);
		box-shadow:
			0 10px 30px -14px rgb(0 0 0 / 0.35),
			inset 0 1px 0 var(--inset-highlight);
		padding: 10px 10px 8px 14px;
		transition:
			border-color 0.15s ease,
			box-shadow 0.15s ease;
	}
	.composer:focus-within {
		border-color: color-mix(in oklch, var(--primary) 55%, var(--border));
	}
	.composer.over {
		border-color: var(--ring);
		background: color-mix(in oklch, var(--primary) 6%, var(--surface));
	}
	.thumbs {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		margin: 2px 0 8px;
		padding: 0;
		list-style: none;
	}
	.thumbs li {
		position: relative;
		display: grid;
		place-items: center;
		width: 56px;
		height: 56px;
		border: 1px solid var(--border);
		border-radius: 8px;
		background: var(--elevated);
		overflow: hidden;
	}
	.thumbs img {
		width: 100%;
		height: 100%;
		object-fit: cover;
	}
	.rm {
		position: absolute;
		top: 3px;
		right: 3px;
		display: grid;
		place-items: center;
		width: 18px;
		height: 18px;
		border-radius: 50%;
		border: 0;
		background: color-mix(in oklch, var(--background) 80%, transparent);
		color: var(--foreground);
		cursor: pointer;
	}
	.rm:hover {
		background: var(--background);
	}
	.rm:focus-visible {
		outline: 2px solid var(--ring);
		outline-offset: 1px;
	}
	textarea {
		display: block;
		width: 100%;
		min-height: 44px;
		max-height: 168px;
		border: 0;
		background: transparent;
		resize: none;
		outline: none;
		font-size: var(--text-sm);
		line-height: 1.5;
		color: var(--foreground);
	}
	textarea::placeholder {
		color: var(--muted-foreground);
	}
	.bar {
		display: flex;
		align-items: center;
		gap: 6px;
		margin-top: 4px;
	}
	.hint {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-size: var(--text-2xs);
		color: var(--muted-foreground);
	}
	.hint.err {
		color: var(--error);
	}
	.hint.live {
		color: var(--primary);
	}
	.rec {
		color: #fff !important;
		background: var(--error) !important;
		animation: rec-pulse 1.2s ease-in-out infinite;
	}
	@keyframes rec-pulse {
		50% {
			opacity: 0.65;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.rec {
			animation: none;
		}
	}
</style>
