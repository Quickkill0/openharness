// @vitest-environment jsdom
/** The llama.cpp installer only speaks for install failures. */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/svelte';
import InstallWizard from './InstallWizard.svelte';

const engine = vi.hoisted(() => ({ status: { phase: 'idle' } as Record<string, unknown> }));

vi.mock('$lib/stores/engine.svelte', () => ({
	engineStore: {
		get status() {
			return engine.status;
		},
		get phase() {
			return engine.status.phase;
		},
		error: null,
	},
	installEngine: vi.fn(),
}));

const gpu = vi.hoisted(() => ({ status: { kind: 'unavailable' } as Record<string, unknown> }));

vi.mock('$lib/stores/gpu.svelte', () => ({
	gpuStore: {
		get status() {
			return gpu.status;
		},
		get hasGpu() {
			return gpu.status.kind === 'available';
		},
	},
}));

afterEach(() => {
	cleanup();
	gpu.status = { kind: 'unavailable' };
});

function nvidia(cuda_major: number, cuda_minor: number) {
	return {
		kind: 'available',
		name: 'NVIDIA GeForce RTX 4090',
		driver_version: '580.00',
		cuda_major,
		cuda_minor,
	};
}

describe('InstallWizard build promise', () => {
	it('promises the CUDA 12.4 build when the driver runs CUDA 12.4', () => {
		engine.status = { phase: 'idle' };
		gpu.status = nvidia(12, 4);
		render(InstallWizard, { open: true });
		expect(screen.getByText(/CUDA 12\.4 build/)).toBeTruthy();
		expect(screen.queryByText(/CPU build/)).toBeNull();
	});

	it('promises the CPU build when the driver only runs CUDA 12.2', () => {
		engine.status = { phase: 'idle' };
		gpu.status = nvidia(12, 2);
		render(InstallWizard, { open: true });
		expect(screen.getByText(/CPU build/)).toBeTruthy();
		expect(screen.getByText(/can't run CUDA 12\.4/)).toBeTruthy();
	});
});

describe('InstallWizard failure ownership', () => {
	it('does not report a native startup failure as an install failure', () => {
		engine.status = { phase: 'failed', error: 'native startup died', launcher: 'ssd_stream' };
		render(InstallWizard, { open: true });
		expect(screen.queryByText(/install failed/i)).toBeNull();
		expect(screen.queryByText(/native startup died/)).toBeNull();
	});

	it('still reports a real install failure', () => {
		engine.status = { phase: 'failed', error: 'download broke' };
		render(InstallWizard, { open: true });
		expect(screen.getByText(/install failed/i)).toBeTruthy();
		expect(screen.getByText(/download broke/)).toBeTruthy();
	});
});
