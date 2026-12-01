import { describe, expect, it } from 'vitest';
import { isAdapterFile, isProjectorGguf } from './repo-files';

describe('isProjectorGguf', () => {
	it('matches single-file mmproj GGUFs only', () => {
		expect(isProjectorGguf('mmproj-F16.gguf')).toBe(true);
		expect(isProjectorGguf('vision/gemma-3-4b-mmproj-f32.GGUF')).toBe(true);
		expect(isProjectorGguf('gemma-3-4b-it-Q4_K_M.gguf')).toBe(false);
		expect(isProjectorGguf('mmproj/README.md')).toBe(false);
		expect(isProjectorGguf('mmproj-F16-00001-of-00002.gguf')).toBe(false);
	});
});

describe('isAdapterFile', () => {
	it('matches PEFT and LoRA weight files', () => {
		expect(isAdapterFile('adapter_config.json')).toBe(true);
		expect(isAdapterFile('checkpoint/adapter_model.safetensors')).toBe(true);
		expect(isAdapterFile('pytorch_lora_weights.safetensors')).toBe(true);
	});

	it('ignores complete model weights', () => {
		expect(isAdapterFile('model.safetensors')).toBe(false);
		expect(isAdapterFile('unet/diffusion_pytorch_model.safetensors')).toBe(false);
		expect(isAdapterFile('Qwen3-4B-RPG-Q4_K_M.gguf')).toBe(false);
		expect(isAdapterFile('config.json')).toBe(false);
	});
});
