export const allowedMriTypes = ['image/jpeg', 'image/png'];
export const maxMriBytes = 100 * 1024 * 1024;

export function validateMriFile(file) {
  if (!file) return 'Choose an MRI image file to continue.';

  const extension = file.name.split('.').pop()?.toLowerCase();
  if (extension === 'dcm' || extension === 'dicom' || file.type === 'application/dicom') {
    return 'DICOM files may be stored, but this analysis workflow accepts JPEG and PNG images only.';
  }

  const expectedType = extension === 'jpg' || extension === 'jpeg'
    ? 'image/jpeg'
    : extension === 'png' ? 'image/png' : null;
  if (!expectedType) return 'Choose a JPEG (.jpg/.jpeg) or PNG (.png) image for inference.';
  if (file.type && file.type !== 'application/octet-stream' && file.type !== expectedType) {
    return `The file extension and MIME type do not match. Choose a valid ${expectedType === 'image/png' ? 'PNG' : 'JPEG'} image.`;
  }
  if (file.size > maxMriBytes) return 'The file must be smaller than 100 MB.';
  if (file.size === 0) return 'The selected file is empty.';
  return '';
}
