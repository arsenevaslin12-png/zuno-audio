import { useSyncExternalStore } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getAppSetting, getInvokeErrorMessage } from "../../internal/appSettings";
import { readLocalJsonSetting, writeLocalJsonSetting } from "../../internal/durableLocalSetting";
import { logInternalWarn } from "../../internal/logging";

export const MAX_OUTPUT_GAIN_DB = 60;
const KEY = "output-gain-db-v1";
const CHANGE_EVENT = "output-gain-change";

function isOutputGain(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value)
    && value >= 0 && value <= MAX_OUTPUT_GAIN_DB;
}

let currentGain = 0;
const readGain = () => currentGain;

function applyGain(db: number): Promise<void> {
  return invoke<void>("native_audio_set_output_gain", { db }).catch((error: unknown) => {
    logInternalWarn("Output gain apply failed", { error: getInvokeErrorMessage(error) });
  });
}

function subscribe(listener: () => void): () => void {
  window.addEventListener(CHANGE_EVENT, listener);
  return () => window.removeEventListener(CHANGE_EVENT, listener);
}

export function setOutputGain(db: number): void {
  if (!isOutputGain(db) || db === readGain()) return;
  currentGain = db;
  writeLocalJsonSetting(KEY, db);
  void applyGain(db);
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

export async function hydrateOutputGain(): Promise<void> {
  const storedGain = await getAppSetting<unknown>(KEY);
  currentGain = isOutputGain(storedGain)
    ? storedGain
    : readLocalJsonSetting(KEY, isOutputGain) ?? 0;
  await applyGain(currentGain);
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

export function useOutputGain(): number {
  return useSyncExternalStore(subscribe, readGain, () => 0);
}
