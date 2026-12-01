/**
 * File-name checks over a Hugging Face repo's file list, shared by the
 * detail pane (runnability) and the file tree (downloads) so both agree.
 */
import { splitGgufPart } from '$lib/splitGguf';

function basename(path: string): string {
	return (path.split('/').pop() ?? path).toLowerCase();
}

/** A downloadable vision projector: a single-file mmproj GGUF. */
export function isProjectorGguf(path: string): boolean {
	return path.toLowerCase().endsWith('.gguf') && basename(path).includes('mmproj') && !splitGgufPart(path);
}
