export const SUPPORTED_IMAGE_MIME_TYPES = ['image/jpeg', 'image/png'];
export const SUPPORTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png'];
export const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB (~13.3 MB base64, fits backend 14M char limit)

/**
 * Validate that a file is a supported JPEG or PNG image and within size limits.
 * @param {File} file
 * @returns {{ valid: boolean, error?: string }}
 */
export function validateImageFile(file) {
  if (!file) {
    return { valid: false, error: 'No image file selected.' };
  }

  const lowerName = (file.name || '').toLowerCase();
  const hasValidExtension = SUPPORTED_IMAGE_EXTENSIONS.some((ext) =>
    lowerName.endsWith(ext)
  );
  const hasValidMime = SUPPORTED_IMAGE_MIME_TYPES.includes(file.type);

  if (!hasValidMime || !hasValidExtension) {
    const shownType = file.type || lowerName.split('.').pop() || 'unknown';
    return {
      valid: false,
      error: `Unsupported image type (${shownType}). Please upload a JPEG (.jpg/.jpeg) or PNG (.png) image.`,
    };
  }

  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return {
      valid: false,
      error: `Image is too large (${formatBytes(file.size)}). Maximum allowed size is ${formatBytes(
        MAX_IMAGE_SIZE_BYTES
      )}.`,
    };
  }

  return { valid: true };
}

/**
 * Read a validated JPEG/PNG File into a data URL, raw base64 string, and dimensions.
 * @param {File} file
 */
export function readImageFile(file) {
  return new Promise((resolve, reject) => {
    const validation = validateImageFile(file);
    if (!validation.valid) {
      reject(new Error(validation.error));
      return;
    }

    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read the selected image file.'));
    reader.onload = () => {
      const dataUrl = String(reader.result || '');
      const commaIndex = dataUrl.indexOf(',');
      const base64 = commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : dataUrl;

      const img = new Image();
      img.onload = () => {
        resolve({
          name: file.name,
          mimeType: file.type,
          formatLabel: file.type === 'image/png' ? 'PNG' : 'JPEG',
          size: file.size,
          width: img.naturalWidth,
          height: img.naturalHeight,
          dataUrl,
          base64,
        });
      };
      img.onerror = () => reject(new Error('The selected file could not be decoded as a valid JPEG or PNG image.'));
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  });
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
