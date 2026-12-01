import { describe, expect, it } from 'vitest';
import { isProjectorGguf } from './repo-files';

describe('isProjectorGguf', () => {
	it('matches single-file mmproj GGUFs only', () => {
		expect(isProjectorGguf('mmproj-F16.gguf')).toBe(true);
		expect(isProjectorGguf('vision/gemma-3-4b-mmproj-f32.GGUF')).toBe(true);
		expect(isProjectorGguf('gemma-3-4b-it-Q4_K_M.gguf')).toBe(false);
		expect(isProjectorGguf('mmproj/README.md')).toBe(false);
		expect(isProjectorGguf('mmproj-F16-00001-of-00002.gguf')).toBe(false);
	});
});
