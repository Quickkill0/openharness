<script lang="ts">
	/**
	 * DescribeTask — image to text. A vision chat model (a GGUF whose repo has
	 * an mmproj projector installed beside it) reads one image and answers a
	 * prompt; the reply streams onto the stage. It runs on the chat engine, not
	 * the Python worker: picking a model that isn't the one loaded loads it into
	 * the text slot first, the same as Chat's picker.
	 *
	 * "Send to Describe" on an Image result or in the Library fills the image.
	 * "Use as image prompt" hands the text to the Image tab.
	 */
	import { onMount } from 'svelte';
	import Icon from '$lib/components/shell/Icon.svelte';
	import ModelPicker from './ModelPicker.svelte';
	import TaskShell from './TaskShell.svelte';
	import ImageInput from './ImageInput.svelte';
	import { fileSrc } from '$lib/ipc/backend';
	import { cancelDescribe, describeImage } from '$lib/ipc/commands';
	import { engineStore, initEngineStore } from '$lib/stores/engine.svelte';
	import { ledgerStore, loadModel } from '$lib/stores/ledger.svelte';
	import { studio, takeDescribeInput } from '$lib/stores/studio.svelte';
	import { addToast } from '$lib/stores/toasts.svelte';
	import type { InstalledModel } from '$lib/types';

	interface Props {
		/** The Describe tab is showing. */
		active?: boolean;
		/** Hand the description to the Image tab as its prompt. */
		onuseprompt?: (text: string) => void;
	}

	let { active = true, onuseprompt }: Props = $props();

	const DEFAULT_PROMPT = 'Describe this image in detail.';
	const PRESETS = [
		{ label: 'Describe', prompt: DEFAULT_PROMPT },
		{ label: 'Read the text', prompt: 'Transcribe all of the text in this image, keeping its layout.' },
		{ label: 'Image prompt', prompt: 'Write a one-paragraph prompt that would recreate this image with an image generator.' },
	];
	const VISION_FILTER = (m: InstalledModel) => m.caps.workflows.includes('chat') && !!m.caps.vision;

	let model = $state('');
	let selected = $state<InstalledModel | null>(null);
	let image = $state<string | null>(null);
	let prompt = $state(DEFAULT_PROMPT);

	type Phase = 'idle' | 'loading' | 'reading' | 'streaming';
	let phase = $state<Phase>('idle');
	let output = $state('');
	let error = $state<string | null>(null);
	/** What the shown output was made from, for its caption. */
	let shown = $state<{ image: string; model: string } | null>(null);
	let copied = $state(false);
	let picker = $state<ReturnType<typeof ModelPicker> | null>(null);

	const busy = $derived(phase !== 'idle');
	const canSubmit = $derived(!!model && !!image && prompt.trim().length > 0 && !busy);
	// Loaded *with* its projector: a server started before the projector was
	// installed can't read images, so Describe reloads it.
	const loadedHere = $derived(engineStore.readsImages && engineStore.currentModelId === model);

	onMount(() => void initEngineStore());

	// The tab stays mounted, so re-read the catalog each time it is shown: a
	// projector that finished downloading meanwhile makes a new vision model.
	let wasActive = false;
	$effect(() => {
		if (active && !wasActive) void picker?.refresh();
		wasActive = active;
	});

	// "Send to Describe" hands a path over through the store.
	$effect(() => {
		if (!studio.describeInput) return;
		const path = takeDescribeInput();
		if (path) image = path;
	});

	async function describe() {
		if (!canSubmit || !image) return;
		// What was asked, fixed at submit: the inputs stay editable while the
		// model loads, and the result must match the image it shows.
		const req = { model, image, prompt: prompt.trim(), label: selected?.display_name ?? model };
		error = null;
		output = '';
		copied = false;
		shown = { image: req.image, model: req.label };
		try {
			if (!loadedHere) {
				phase = 'loading';
				const ok = await loadModel(req.model, 'text');
				if (!ok) {
					phase = 'idle';
					shown = null;
					return;
				}
			}
			phase = 'reading';
			const text = await describeImage(req.image, req.prompt, (ev) => {
				if (ev.type === 'token') {
					phase = 'streaming';
					output += ev.delta;
				}
			});
			// The final text is authoritative (a cancel keeps what streamed).
			if (text) output = text;
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			phase = 'idle';
		}
	}

	async function stop() {
		try {
			await cancelDescribe();
		} catch (e) {
			addToast(`Couldn't stop: ${e}`, 'error');
		}
	}

	async function copy() {
		try {
			await navigator.clipboard.writeText(output);
			copied = true;
			setTimeout(() => (copied = false), 1500);
		} catch {
			addToast("Couldn't copy to the clipboard.", 'error');
		}
	}

	const stageText = $derived(
		phase === 'loading'
			? `Loading ${selected?.display_name ?? 'the model'}`
			: phase === 'reading'
				? 'Reading the image'
				: '',
	);
</script>

<TaskShell>
	{#snippet controls()}
		<ModelPicker
			hfTask="image-text-to-text"
			capsFilter={VISION_FILTER}
			valueKind="id"
			emptyHint="vision"
			bind:value={model}
			bind:this={picker}
			onmodel={(m) => (selected = m)}
		/>
		{#if model && !loadedHere && !busy}
			<p class="wb-help">
				{ledgerStore.isLoading(model) ? 'Loading this model…' : 'Loads into the chat slot when you press Describe, replacing the chat model.'}
			</p>
		{/if}

		<ImageInput
			value={image}
			label="Image"
			hint="required"
			required
			forVision
			onchange={(p) => (image = p)}
		/>

		<div class="st-field">
			<label for="describe-prompt" class="st-label">What to ask</label>
			<textarea id="describe-prompt" class="wb-input" bind:value={prompt} rows="4"></textarea>
			<div class="presets" role="group" aria-label="Prompt presets">
				{#each PRESETS as p (p.label)}
					<button
						type="button"
						class="wb-btn sm {prompt === p.prompt ? 'on' : 'ghost'}"
						aria-pressed={prompt === p.prompt}
						onclick={() => (prompt = p.prompt)}>{p.label}</button
					>
				{/each}
			</div>
		</div>
	{/snippet}

	{#snippet action()}
		{#if busy}
			<button type="button" class="wb-btn" onclick={stop} disabled={phase === 'loading'}>
				<Icon name="stop" size={15} /> Stop
			</button>
		{:else}
			<button type="button" class="wb-btn primary" disabled={!canSubmit} onclick={describe}>
				<Icon name="eye" size={15} /> Describe
			</button>
		{/if}
	{/snippet}

	{#snippet stage()}
		{#if shown && (output || busy || error)}
			<div class="out" aria-live="polite">
				<img src={fileSrc(shown.image)} alt="Being described" class="st-out thumb" />
				<div class="text-col">
					{#if error}
						<div class="err" role="alert">
							<Icon name="info" size={14} />
							<span>{error}</span>
						</div>
					{/if}
					{#if output}
						<p class="reply">{output}{#if phase === 'streaming'}<span class="caret" aria-hidden="true"></span>{/if}</p>
					{:else if stageText}
						<p class="wait"><span class="spin" aria-hidden="true"></span>{stageText}</p>
					{/if}
					{#if output && !busy}
						<div class="acts">
							<button type="button" class="wb-btn sm" onclick={copy}>
								<Icon name={copied ? 'check' : 'copy'} size={13} />
								{copied ? 'Copied' : 'Copy'}
							</button>
							{#if onuseprompt}
								<button type="button" class="wb-btn sm" onclick={() => onuseprompt?.(output)} title="Open the Image tab with this text as the prompt">
									<Icon name="sparkles" size={13} /> Use as image prompt
								</button>
							{/if}
						</div>
					{/if}
					<p class="st-cap"><span class="truncate">{shown.model}</span></p>
				</div>
			</div>
		{:else}
			<span class="st-idle-ic"><Icon name="eye" size={24} /></span>
			<b class="st-idle-t">Nothing described yet</b>
			<p class="st-idle-p">
				Pick a vision model, add an image and press Describe. Vision models are chat GGUFs whose repo has an mmproj file, such as Gemma 3 or Qwen2.5-VL; install both from the Store.
			</p>
		{/if}
	{/snippet}
</TaskShell>

<style>
	.presets {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
	}
	.presets .on {
		border-color: var(--ring);
		color: var(--foreground);
	}
	.out {
		display: grid;
		grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
		gap: 20px;
		align-items: start;
		width: 100%;
		max-width: 960px;
		height: 100%;
		min-height: 0;
	}
	.thumb {
		width: 100%;
		max-height: 60vh;
	}
	.text-col {
		display: flex;
		flex-direction: column;
		gap: 12px;
		min-width: 0;
		max-height: 100%;
		overflow-y: auto;
	}
	.reply {
		white-space: pre-wrap;
		font-size: var(--text-sm);
		line-height: 1.6;
		color: var(--foreground);
	}
	.caret {
		display: inline-block;
		width: 7px;
		height: 1em;
		margin-left: 2px;
		vertical-align: text-bottom;
		background: var(--primary);
		animation: blink 1s steps(2) infinite;
	}
	@keyframes blink {
		50% {
			opacity: 0;
		}
	}
	.wait {
		display: flex;
		align-items: center;
		gap: 8px;
		font-size: var(--text-sm);
		color: var(--muted-foreground);
	}
	.spin {
		width: 12px;
		height: 12px;
		border-radius: 50%;
		border: 2px solid color-mix(in oklch, var(--primary) 30%, transparent);
		border-top-color: var(--primary);
		animation: spin 0.8s linear infinite;
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}
	.err {
		display: flex;
		gap: 8px;
		padding: 10px 12px;
		border: 1px solid color-mix(in oklch, var(--error) 40%, var(--border));
		border-radius: 8px;
		background: color-mix(in oklch, var(--error) 8%, transparent);
		font-size: var(--text-xs);
		color: var(--foreground);
	}
	.acts {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
	}
	.text-col .st-cap {
		justify-content: flex-start;
	}
	@media (max-width: 1180px) {
		.out {
			grid-template-columns: minmax(0, 1fr);
		}
		.thumb {
			max-height: 32vh;
			width: auto;
			max-width: 100%;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.caret,
		.spin {
			animation: none;
		}
	}
</style>
