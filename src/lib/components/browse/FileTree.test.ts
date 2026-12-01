// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import FileTree from './FileTree.svelte';
import { mockInvoke } from '$lib/ipc/mock';
import { startDownload, startRepoDownload, listDownloads } from '$lib/ipc/commands';
import { downloadStore, clear } from '$lib/stores/downloads.svelte';
import { toasts } from '$lib/stores/toasts.svelte';
import type { HfFile, InstalledModel, QuantFit } from '$lib/types';

vi.mock('$lib/ipc/commands', () => ({
    startDownload: vi.fn(async () => 'single'),
    startRepoDownload: vi.fn(async () => 'group'),
    listDownloads: vi.fn(async () => []),
}));

const repoId = 'unsloth/GLM-5.3-Flash-GGUF';
async function fixture() {
    const files = await mockInvoke<HfFile[]>('hf_model_tree', { repoId });
    const quantFits = await mockInvoke<QuantFit[]>('store_quant_fits', { files });
    return { files, quantFits };
}

afterEach(() => { cleanup(); clear(); vi.clearAllMocks(); });

const projector = (files: HfFile[]) => files.find((f) => f.path === 'mmproj-F16.gguf')!;

describe('split GGUF Store rows', () => {
    it('offers a complete set without GPU estimates and forwards the known HF task', async () => {
        const { files } = await fixture();
        render(FileTree, { files, repoId, quantFits: [], task: 'feature-extraction' });
        const table = screen.getByRole('table');
        expect(within(table).getAllByRole('row')).toHaveLength(2);
        const row = within(table).getByText(/split · 4 parts/).closest('tr')!;
        expect(row.textContent).toContain('100.6 GB');
        expect(row.textContent).toContain('No GPU estimate');
        await fireEvent.click(within(row).getByRole('button'));
        await waitFor(() => expect(startRepoDownload).toHaveBeenCalledWith({
            repoId, revision: 'main', format: 'gguf', task: 'feature-extraction',
            files: files.filter((f) => f.path.startsWith('UD-Q2_K_XL/')),
        }));
        // The repo's vision projector rides along as its own single download.
        await waitFor(() => expect(startDownload).toHaveBeenCalledWith(repoId, 'main', projector(files)));
        expect(startDownload).toHaveBeenCalledOnce();
    });
    it('shows one row with total size and four parts, and queues only the whole set', async () => {
        const { files, quantFits } = await fixture();
        const members = files.filter((f) => f.path.startsWith('UD-Q2_K_XL/'));
        const ondownloadqueued = vi.fn();
        vi.mocked(listDownloads).mockResolvedValueOnce(members.map((f, i) => ({
            id: `job-${i}`, group_id: 'group', repo_id: repoId, revision: 'main', file: f.path,
            dest_path: '', total_bytes: f.size, downloaded: 0, chunks: [], status: 'queued',
            created_at: 0, updated_at: 0,
        })));
        render(FileTree, { files, repoId, quantFits: [...quantFits].reverse(), ondownloadqueued });
        const table = screen.getByRole('table');
        // Header and split set. No row per shard, and the projector is no quant.
        expect(within(table).getAllByRole('row')).toHaveLength(2);
        const tag = within(table).getByText(/split · 4 parts/);
        expect(tag.closest('tr')!.textContent).toContain('100.6 GB');
        const download = within(tag.closest('tr')!).getByRole('button', { name: 'Download Q2_K_XL' });
        await fireEvent.click(download);
        await waitFor(() => expect(startRepoDownload).toHaveBeenCalledWith({
            repoId, revision: 'main', files: members, format: 'gguf', task: null,
        }));
        await waitFor(() => expect(ondownloadqueued).toHaveBeenCalledOnce());
        expect(startDownload).toHaveBeenCalledOnce();
        expect(startDownload).toHaveBeenCalledWith(repoId, 'main', projector(files));
        const jobs = [...downloadStore.jobs.values()];
        expect(jobs.filter((j) => j.group_id === 'group')).toHaveLength(4);
        expect(jobs.filter((j) => !j.group_id).map((j) => j.file)).toEqual(['mmproj-F16.gguf']);
        await fireEvent.click(screen.getByRole('button', { name: /All files & formats/ }));
        for (const file of members) expect(screen.queryByRole('button', { name: `Download ${file.path.split('/').pop()}` })).toBeNull();
    });

    it('shows the backend installed refusal without queuing a partial set', async () => {
        const { files } = await fixture();
        const message = 'This model is already installed. Remove it from Models before downloading it again.';
        // AppError serializes as a string at the Tauri boundary.
        vi.mocked(startRepoDownload).mockRejectedValueOnce(message);
        const ondownloadqueued = vi.fn();
        render(FileTree, { files, repoId, quantFits: [], installed: [], ondownloadqueued });
        const row = screen.getByText(/split · 4 parts/).closest('tr')!;
        await fireEvent.click(within(row).getByRole('button'));
        await waitFor(() => expect(toasts.value.some((t) => t.variant === 'error'
            && t.message === `Download failed: ${message}`)).toBe(true));
        expect(listDownloads).not.toHaveBeenCalled();
        expect(ondownloadqueued).not.toHaveBeenCalled();
        expect(downloadStore.jobs.size).toBe(0);
        expect(within(row).getByRole('button').hasAttribute('disabled')).toBe(false);
    });

    it('marks only the exact complete set installed, not another folder or a partial install', async () => {
        const { files, quantFits } = await fixture();
        const models = await mockInvoke<InstalledModel[]>('list_local_models');
        const glm = models.find((m) => m.repo_id === repoId)!;
        const primary = files.find((f) => f.path.includes('-00001-of-'))!;
        const model = { ...glm, primary_rel_path: primary.path };
        const view = render(FileTree, { files, repoId, quantFits, installed: [model] });
        expect(within(screen.getByRole('table')).getAllByText('Installed')).toHaveLength(1);
        await view.rerender({ files, repoId, quantFits, installed: [{ ...model, file_count: 3 }] });
        expect(within(screen.getByRole('table')).queryByText('Installed')).toBeNull();
        await view.rerender({ files, repoId, quantFits, installed: [{ ...model, primary_rel_path: primary.path.replace('UD-Q2_K_XL/', 'other/') }] });
        expect(within(screen.getByRole('table')).queryByText('Installed')).toBeNull();
    });
});

describe('vision projector downloads', () => {
    const visionRepo = 'unsloth/gemma-3-4b-it-GGUF';
    const files: HfFile[] = [
        { path: 'gemma-3-4b-it-Q4_K_M.gguf', size: 2_490_000_000, is_lfs: true },
        { path: 'mmproj-F32.gguf', size: 1_700_000_000, is_lfs: true },
        { path: 'mmproj-F16.gguf', size: 851_000_000, is_lfs: true },
    ];

    async function downloadQuant(props: Partial<{ installed: InstalledModel[] }> = {}) {
        render(FileTree, { files, repoId: visionRepo, quantFits: [], ...props });
        await fireEvent.click(screen.getByRole('button', { name: /All files & formats/ }));
        await fireEvent.click(screen.getByRole('button', { name: 'Download gemma-3-4b-it-Q4_K_M.gguf' }));
        await waitFor(() => expect(startDownload).toHaveBeenCalledWith(visionRepo, 'main', files[0]));
    }

    it('queues the F16 projector with a chat quant, once', async () => {
        vi.mocked(startDownload).mockResolvedValueOnce('quant').mockResolvedValueOnce('proj')
            .mockResolvedValueOnce('quant-2');
        await downloadQuant();
        await waitFor(() => expect(startDownload).toHaveBeenCalledTimes(2));
        expect(startDownload).toHaveBeenLastCalledWith(visionRepo, 'main', files[2]);
        expect(toasts.value.some((t) => t.message.includes('mmproj-F16.gguf'))).toBe(true);
        expect(downloadStore.jobs.get('proj')?.file).toBe('mmproj-F16.gguf');
        vi.mocked(startDownload).mockClear();
        await fireEvent.click(screen.getByRole('button', { name: 'Download gemma-3-4b-it-Q4_K_M.gguf' }));
        await waitFor(() => expect(startDownload).toHaveBeenCalledWith(visionRepo, 'main', files[0]));
        // The projector is already downloading, so it is not queued again.
        expect(startDownload).toHaveBeenCalledOnce();
    });

    it('skips an installed projector and keeps the quant when the projector fails to start', async () => {
        const models = await mockInvoke<InstalledModel[]>('list_local_models');
        const mmproj = models.find((m) => m.id === 'gemma-3-4b-it-mmproj-f16')!;
        await downloadQuant({ installed: [{ ...mmproj, primary_sha256: null }] });
        expect(startDownload).toHaveBeenCalledOnce();
        cleanup(); clear(); vi.clearAllMocks();

        vi.mocked(startDownload).mockResolvedValueOnce('quant').mockRejectedValueOnce('disk full');
        await downloadQuant();
        await waitFor(() => expect(toasts.value.some((t) => t.variant === 'warning'
            && t.message.includes('disk full'))).toBe(true));
        expect(downloadStore.jobs.has('quant')).toBe(true);
    });
});
