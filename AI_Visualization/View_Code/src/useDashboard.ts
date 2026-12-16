import { useEffect, useState } from 'react';
import { emptySnapshot } from '../shared/protocol';
import type { Snapshot } from '../shared/protocol';

export function useDashboard() {
  const [snapshot, setSnapshot] = useState<Snapshot>(emptySnapshot);
  const [connected, setConnected] = useState(false);
  const [now, setNow] = useState(Date.now());
  const [error, setError] = useState('');

  useEffect(() => {
    const stream = new EventSource('/api/stream');
    const handle = (event: MessageEvent<string>) => {
      try {
        const data = JSON.parse(event.data) as Snapshot;
        if (data.protocolVersion !== 1 || !Number.isFinite(data.revision)) {
          throw new Error('不支持的服务协议');
        }
        setSnapshot(data);
        setNow(Date.now());
        setConnected(true);
        setError('');
      } catch {
        setError('数据格式异常，请检查服务版本');
        setConnected(false);
      }
    };
    stream.addEventListener('snapshot', handle);
    stream.onerror = () => {
      setConnected(false);
      setError('大屏服务连接中断，正在自动重连');
    };
    const timer = window.setInterval(() => setNow(Date.now()), 50);
    return () => {
      stream.close();
      window.clearInterval(timer);
    };
  }, []);

  return { snapshot, connected, now, error };
}
