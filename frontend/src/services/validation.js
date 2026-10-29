export const allowedMriTypes = ['image/jpeg', 'image/png', 'application/dicom', 'application/octet-stream'];
export const maxMriBytes = 100 * 1024 * 1024;

export function validateMriFile(file) {
  if (!file) return 'Choose an MRI image file to continue.';
  const extension = file.name.split('.').pop()?.toLowerCase();
  if (!allowedMriTypes.includes(file.type) && !['dcm', 'dicom', 'jpg', 'jpeg', 'png'].includes(extension)) return 'Use a DICOM, JPG, or PNG file.';
  if (file.size > maxMriBytes) return 'The file must be smaller than 100 MB.';
  if (file.size === 0) return 'The selected file is empty.';
  return '';
}
