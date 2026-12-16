export type Saved = {
  locationId: string | null;
  assetId: string | null;
  favoriteIds: string[];
};

export const storageKey = 'ai-eyes-campus-catalog-v1';

export function readSaved(storage: Pick<Storage, 'getItem'>): Saved {
  try {
    const value = JSON.parse(storage.getItem(storageKey) || '{}');
    return {
      locationId: typeof value.locationId === 'string' ? value.locationId : null,
      assetId: typeof value.assetId === 'string' ? value.assetId : null,
      favoriteIds: Array.isArray(value.favoriteIds)
        ? value.favoriteIds.filter((id: unknown): id is string => typeof id === 'string')
        : [],
    };
  } catch {
    return { locationId: null, assetId: null, favoriteIds: [] };
  }
}

export function writeSaved(storage: Pick<Storage, 'setItem'>, value: Saved) {
  storage.setItem(storageKey, JSON.stringify(value));
}

export function normalizeSaved(
  value: Saved,
  locations: readonly { id: string }[],
  assets: readonly { id: string; locationId: string }[],
): Saved {
  const knownLocations = new Set(locations.map((item) => item.id));
  const knownAssets = new Map(assets.map((item) => [item.id, item.locationId]));
  const locationId = value.locationId && knownLocations.has(value.locationId)
    ? value.locationId : null;
  const assetId = value.assetId && knownAssets.get(value.assetId) === locationId
    ? value.assetId : null;
  return {
    locationId,
    assetId,
    favoriteIds: [...new Set(value.favoriteIds.filter((id) => knownAssets.has(id)))],
  };
}

export function toggleFavorite(value: Saved, assetId: string, locationId: string): Saved {
  const favoriteIds = value.favoriteIds.includes(assetId)
    ? value.favoriteIds.filter((id) => id !== assetId)
    : [...value.favoriteIds, assetId];
  return { ...value, locationId, assetId, favoriteIds };
}
