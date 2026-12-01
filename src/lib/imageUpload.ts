/**
 * Turn an image the user picked, dropped or pasted into bytes the backend can
 * save under the assets dir (`saveImageInput`). Shared by Studio's image slots
 * and the chat composer.
 *
 * Vision models read images through llama-server's bundled loader, which
 * can't decode WebP, so `forVision` re-encodes WebP as PNG in the webview.
 */
import { saveImageInput } from "$lib/ipc/commands";

const MIME_EXT: Record<string, string> = {
  "image/png": "png",
  "image/jpeg": "jpg",
  "image/webp": "webp",
  "image/bmp": "bmp",
};
const EXTS = ["png", "jpg", "jpeg", "webp", "bmp"];

/** Largest file accepted from the user (the image pipeline's own limit). */
export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
/** Vision models get at most this much per image (matches the backend). */
export const MAX_VISION_BYTES = 20 * 1024 * 1024;

/** The `accept` attribute for a file input that feeds `saveImageFile`. */
export const IMAGE_ACCEPT =
  ".png,.jpg,.jpeg,.webp,.bmp,image/png,image/jpeg,image/webp,image/bmp";

export function imageExtOf(file: File): string | null {
  const fromName = file.name.split(".").pop()?.toLowerCase() ?? "";
  if (EXTS.includes(fromName)) return fromName;
  return MIME_EXT[file.type] ?? null;
}

function readBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ""));
    r.onerror = () => reject(r.error ?? new Error("could not read the file"));
    r.readAsDataURL(blob);
  });
}

async function toPng(file: File): Promise<Blob> {
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("the image could not be converted");
    ctx.drawImage(bitmap, 0, 0);
    return await new Promise<Blob>((resolve, reject) =>
      canvas.toBlob(
        (b) =>
          b
            ? resolve(b)
            : reject(new Error("the image could not be converted")),
        "image/png",
      ),
    );
  } finally {
    bitmap.close();
  }
}

/**
 * Validate and save one image file; resolves to its path under the assets dir.
 * Rejects with a plain-language message the caller can show as is.
 */
export async function saveImageFile(
  file: File,
  opts: { forVision?: boolean } = {},
): Promise<string> {
  let ext = imageExtOf(file);
  if (!ext) throw new Error("Use a PNG, JPEG, WebP or BMP image.");
  if (file.size > MAX_UPLOAD_BYTES)
    throw new Error("That image is over 50 MB. Pick a smaller one.");
  let blob: Blob = file;
  if (opts.forVision && ext === "webp") {
    blob = await toPng(file);
    ext = "png";
  }
  if (opts.forVision && blob.size > MAX_VISION_BYTES) {
    throw new Error(
      "That image is over 20 MB, too large for a vision model. Pick a smaller one.",
    );
  }
  return saveImageInput(await readBase64(blob), ext);
}

/** The image files in a paste or drop (empty when there are none). */
export function imageFilesFrom(list: DataTransfer | null | undefined): File[] {
  if (!list) return [];
  const files = [...(list.files ?? [])].filter(
    (f) => f.type.startsWith("image/") || imageExtOf(f),
  );
  if (files.length) return files;
  return [...(list.items ?? [])]
    .filter((i) => i.kind === "file" && i.type.startsWith("image/"))
    .map((i) => i.getAsFile())
    .filter((f): f is File => !!f);
}
