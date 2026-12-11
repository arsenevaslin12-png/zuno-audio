import { useSyncExternalStore } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  hydrateLocalBooleanSetting,
  readLocalBooleanSetting,
  writeLocalBooleanSetting,
} from "../../internal/durableLocalSetting";
import { logInternalWarn } from "../../internal/logging";

/** Applies a fixed gain per track, based on a provider measurement or local PCM. */
const STORAGE_KEY = "volume-normalization-enabled";
const CHANGE_EVENT = "volume-normalization-change";
const DEFAULT_ENABLED = true;

const readEnabled = () => readLocalBooleanSetting(STORAGE_KEY, DEFAULT_ENABLED);

function subscribe(callback: () => void) {
  window.addEventListener(CHANGE_EVENT, callback);
  window.addEventListener("storage", callback);
  return () => {
    window.removeEventListener(CHANGE_EVENT, callback);
    window.removeEventListener("storage", callback);
  };
}

function applyToEngine(): Promise<void> {
  return invoke<void>("native_audio_set_normalization", { enabled: readEnabled() }).catch((error: unknown) => {
    logInternalWarn("volume normalization apply failed", { error: String(error) });
  });
}

export function setVolumeNormalization(enabled: boolean): void {
  writeLocalBooleanSetting(STORAGE_KEY, enabled, CHANGE_EVENT);
  void applyToEngine();
}

export async function hydrateVolumeNormalization(): Promise<void> {
  await hydrateLocalBooleanSetting(STORAGE_KEY, DEFAULT_ENABLED, CHANGE_EVENT);
  await applyToEngine();
}

export function useVolumeNormalization(): boolean {
  return useSyncExternalStore(subscribe, readEnabled, () => DEFAULT_ENABLED);
}
