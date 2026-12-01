<script lang="ts">
	/**
	 * One-image slot for Studio: the Image page's starting image (img2img /
	 * edit) and the Describe page's image. The user picks, drops or pastes an
	 * image; it is saved under the assets dir and `value` becomes its absolute
	 * path. "Send to Edit" / "Send to Describe" set `value` directly to an
	 * existing library file. `forVision` re-encodes WebP as PNG, which
	 * llama-server's image loader can't read.
	 */
	import Icon from '$lib/components/shell/Icon.svelte';
	import { fileSrc } from '$lib/ipc/backend';
	import { IMAGE_ACCEPT, imageFilesFrom, saveImageFile } from '$lib/imageUpload';
	import { addToast } from '$lib/stores/toasts.svelte';

	interface Props {
		value: string | null;
		/** The selected model can't run without an image. */
		required?: boolean;
		label?: string;
		/** Shown next to the label; defaults to required/optional. */
		hint?: string;
		forVision?: boolean;
		onchange: (path: string | null) => void;
	}

	let { value, required = false, label = 'Starting image', hint, forVision = false, onchange }: Props = $props();

	// Both Studio pages that use this stay mounted, so ids must be unique.
	const labelId = `img-input-${Math.random().toString(36).slice(2, 9)}`;

	let fileEl = $state<HTMLInputElement>();
	let dragging = $state(false);
	let saving = $state(false);

	async function accept(file: File | undefined | null) {
		if (!file) return;
		saving = true;
		try {
			onchange(await saveImageFile(file, { forVision }));
		} catch (e) {
			addToast(`Couldn't use that image: ${e instanceof Error ? e.message : e}`, 'error');
		} finally {
			saving = false;
		}
	}

	function onDrop(e: DragEvent) {
		e.preventDefault();
		dragging = false;
		void accept(imageFilesFrom(e.dataTransfer)[0] ?? e.dataTransfer?.files?.[0]);
	}

	function onPaste(e: ClipboardEvent) {
		const file = imageFilesFrom(e.clipboardData)[0];
		if (!file) return;
		e.preventDefault();
		void accept(file);
	}
</script>

<div class="st-field">
	<span class="st-label" id={labelId}>
		{label}
		<span class="opt">{hint ?? (required ? 'required for this model' : 'optional')}</span>
	</span>
	<input
		bind:this={fileEl}
		type="file"
		accept={IMAGE_ACCEPT}
		class="sr-only"
		tabindex="-1"
		aria-hidden="true"
		onchange={(e) => {
			void accept(e.currentTarget.files?.[0]);
			e.currentTarget.value = '';
		}}
	/>
	{#if value}
		<div class="filled">
			<img src={fileSrc(value)} alt={label} />
			<div class="acts">
				<button type="button" class="wb-btn sm" onclick={() => fileEl?.click()} disabled={saving}>
					<Icon name="refresh" size={13} /> Replace
				</button>
				<button type="button" class="wb-btn sm ghost" onclick={() => onchange(null)} disabled={saving}>
					<Icon name="x" size={13} /> Remove
				</button>
			</div>
		</div>
	{:else}
		<button
			type="button"
			class="drop {dragging ? 'over' : ''} {required ? 'req' : ''}"
			aria-labelledby={labelId}
			disabled={saving}
			onclick={() => fileEl?.click()}
			onpaste={onPaste}
			ondragover={(e) => {
				e.preventDefault();
				dragging = true;
			}}
			ondragleave={() => (dragging = false)}
			ondrop={onDrop}
		>
			<Icon name="upload" size={18} />
			<span>{saving ? 'Adding the image…' : 'Drop an image, paste one, or click to pick'}</span>
		</button>
	{/if}
</div>

<style>
	.opt {
		margin-left: 6px;
		font-weight: 400;
		color: var(--muted-foreground);
	}
	.drop {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 8px;
		width: 100%;
		min-height: 64px;
		padding: 12px;
		border: 1px dashed var(--border);
		border-radius: var(--radius-md, 8px);
		background: transparent;
		color: var(--muted-foreground);
		font-size: var(--text-sm);
		cursor: pointer;
		transition:
			border-color 0.15s ease,
			color 0.15s ease,
			background 0.15s ease;
	}
	.drop:hover,
	.drop.over {
		border-color: var(--ring);
		color: var(--foreground);
		background: color-mix(in oklch, var(--primary) 6%, transparent);
	}
	.drop.req {
		border-color: color-mix(in oklch, var(--warning) 45%, var(--border));
	}
	.drop:focus-visible {
		outline: 2px solid var(--ring);
		outline-offset: 2px;
	}
	.filled {
		display: flex;
		align-items: center;
		gap: 10px;
	}
	.filled img {
		width: 72px;
		height: 72px;
		flex: none;
		object-fit: cover;
		border-radius: var(--radius-md, 8px);
		border: 1px solid var(--border);
	}
	.acts {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
	}
</style>
