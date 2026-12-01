<script lang="ts">
	/**
	 * Starting-image slot for the Image page (img2img / edit). The user picks,
	 * drops or pastes an image; it is saved under the assets dir and `value`
	 * becomes its absolute path. "Send to Edit" sets `value` directly to an
	 * existing library file.
	 */
	import Icon from '$lib/components/shell/Icon.svelte';
	import { fileSrc } from '$lib/ipc/backend';
	import { saveImageInput } from '$lib/ipc/commands';
	import { addToast } from '$lib/stores/toasts.svelte';

	interface Props {
		value: string | null;
		/** The selected model can't run without an image. */
		required?: boolean;
		onchange: (path: string | null) => void;
	}

	let { value, required = false, onchange }: Props = $props();

	const EXTS = ['png', 'jpg', 'jpeg', 'webp', 'bmp'];
	const MIME_EXT: Record<string, string> = {
		'image/png': 'png',
		'image/jpeg': 'jpg',
		'image/webp': 'webp',
		'image/bmp': 'bmp',
	};
	const MAX_BYTES = 50 * 1024 * 1024;

	let fileEl = $state<HTMLInputElement>();
	let dragging = $state(false);
	let saving = $state(false);

	function extOf(file: File): string | null {
		const fromName = file.name.split('.').pop()?.toLowerCase() ?? '';
		if (EXTS.includes(fromName)) return fromName;
		return MIME_EXT[file.type] ?? null;
	}

	function readBase64(file: File): Promise<string> {
		return new Promise((resolve, reject) => {
			const r = new FileReader();
			r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ''));
			r.onerror = () => reject(r.error ?? new Error('could not read the file'));
			r.readAsDataURL(file);
		});
	}

	async function accept(file: File | undefined | null) {
		if (!file) return;
		const ext = extOf(file);
		if (!ext) {
			addToast('Use a PNG, JPEG, WebP or BMP image.', 'error');
			return;
		}
		if (file.size > MAX_BYTES) {
			addToast('That image is over 50 MB. Pick a smaller one.', 'error');
			return;
		}
		saving = true;
		try {
			onchange(await saveImageInput(await readBase64(file), ext));
		} catch (e) {
			addToast(`Couldn't use that image: ${e}`, 'error');
		} finally {
			saving = false;
		}
	}

	function onDrop(e: DragEvent) {
		e.preventDefault();
		dragging = false;
		void accept(e.dataTransfer?.files?.[0]);
	}

	function onPaste(e: ClipboardEvent) {
		const item = [...(e.clipboardData?.items ?? [])].find((i) => i.kind === 'file' && i.type.startsWith('image/'));
		if (!item) return;
		e.preventDefault();
		void accept(item.getAsFile());
	}
</script>

<div class="st-field">
	<span class="st-label" id="img-input-label">
		Starting image
		<span class="opt">{required ? 'required for this model' : 'optional'}</span>
	</span>
	<input
		bind:this={fileEl}
		type="file"
		accept=".png,.jpg,.jpeg,.webp,.bmp,image/png,image/jpeg,image/webp,image/bmp"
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
			<img src={fileSrc(value)} alt="Your starting point" />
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
			aria-labelledby="img-input-label"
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
