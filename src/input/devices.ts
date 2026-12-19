/** Audio input device discovery + remembered choice. */

const STORAGE_KEY = 'piano-learn.inputDeviceId';

export interface AudioInputDevice {
  deviceId: string;
  label: string;
}

/**
 * List audio inputs. Labels are empty until the page has had mic permission once,
 * so we request a throwaway stream first if needed.
 */
export async function listAudioInputs(): Promise<AudioInputDevice[]> {
  let devices = await navigator.mediaDevices.enumerateDevices();
  if (devices.some((d) => d.kind === 'audioinput' && d.label === '')) {
    const s = await navigator.mediaDevices.getUserMedia({ audio: true });
    s.getTracks().forEach((t) => t.stop());
    devices = await navigator.mediaDevices.enumerateDevices();
  }
  return devices
    .filter((d) => d.kind === 'audioinput')
    .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Input ${i + 1}` }));
}

export function rememberedInputDevice(): string | null {
  return localStorage.getItem(STORAGE_KEY);
}

export function rememberInputDevice(deviceId: string): void {
  localStorage.setItem(STORAGE_KEY, deviceId);
}
