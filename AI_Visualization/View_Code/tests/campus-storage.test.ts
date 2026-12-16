import assert from 'node:assert/strict';
import test from 'node:test';
import {
  normalizeSaved, readSaved, toggleFavorite, writeSaved,
} from '../src/campusStorage.ts';

test('收藏和选中资料写入本机索引，刷新后可定位；坏状态安全清空', () => {
  const values = new Map<string, string>();
  const storage = {
    getItem: (key: string) => values.get(key) || null,
    setItem: (key: string, value: string) => { values.set(key, value); },
  };
  writeSaved(storage, {
    locationId: 'indoor-20261109-165408',
    assetId: 'gaussian-replay-1794383138677',
    favoriteIds: ['gaussian-replay-1794383138677'],
  });
  const reopened = readSaved(storage);
  assert.equal(reopened.locationId, 'indoor-20261109-165408');
  assert.equal(reopened.assetId, 'gaussian-replay-1794383138677');
  assert.deepEqual(reopened.favoriteIds, ['gaussian-replay-1794383138677']);
  values.set('ai-eyes-campus-catalog-v1', '{broken');
  assert.deepEqual(readSaved(storage), {
    locationId: null, assetId: null, favoriteIds: [],
  });
});

test('收藏可加可取消，失效资料清理后保留有效选择', () => {
  const empty = { locationId: 'old', assetId: 'gone', favoriteIds: ['gone'] };
  const cleaned = normalizeSaved(empty,
    [{ id: 'indoor' }], [{ id: 'route', locationId: 'indoor' }]);
  assert.deepEqual(cleaned, {
    locationId: null, assetId: null, favoriteIds: [],
  });
  const added = toggleFavorite(cleaned, 'route', 'indoor');
  assert.deepEqual(added.favoriteIds, ['route']);
  const removed = toggleFavorite(added, 'route', 'indoor');
  assert.deepEqual(removed.favoriteIds, []);
  assert.equal(removed.assetId, 'route');
});
