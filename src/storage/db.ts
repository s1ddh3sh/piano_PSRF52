import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { TemplateSet } from '../input/worklet/templates';

/** IndexedDB schema. Bump DB_VERSION and extend `upgrade` when adding stores. */
interface PianoDB extends DBSchema {
  settings: {
    key: string;
    value: unknown;
  };
  /** Calibration template sets, keyed by input device id. */
  calibration: {
    key: string;
    value: TemplateSet & { deviceId: string };
  };
}

const DB_NAME = 'piano-learn';
const DB_VERSION = 1;

let dbPromise: Promise<IDBPDatabase<PianoDB>> | null = null;

export function db(): Promise<IDBPDatabase<PianoDB>> {
  dbPromise ??= openDB<PianoDB>(DB_NAME, DB_VERSION, {
    upgrade(database) {
      database.createObjectStore('settings');
      database.createObjectStore('calibration', { keyPath: 'deviceId' });
    },
  });
  return dbPromise;
}

export async function getSetting<T>(key: string): Promise<T | undefined> {
  return (await (await db()).get('settings', key)) as T | undefined;
}

export async function setSetting(key: string, value: unknown): Promise<void> {
  await (await db()).put('settings', value, key);
}

export async function loadCalibration(deviceId: string): Promise<TemplateSet | undefined> {
  return (await db()).get('calibration', deviceId);
}

export async function saveCalibration(deviceId: string, set: TemplateSet): Promise<void> {
  await (await db()).put('calibration', { ...set, deviceId });
}
