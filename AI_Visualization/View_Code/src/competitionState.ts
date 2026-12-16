export type FrameIdentity = { session: string; sourceEpoch: number; seq: number };
export type AudioIdentity = {
  session: string; sourceEpoch: number; sourceSeq?: number;
  state: string; text: string; phrase: string; seq: number;
};

export function frameKey(frame: FrameIdentity): string {
  return `${frame.session}:${frame.sourceEpoch}:${frame.seq}`;
}

export function mapDeadline(
  requestStart: number, serverAtSend: number,
  deadlineServer: number | null, earlier?: number,
): number | null {
  if (!Number.isFinite(requestStart) || !Number.isFinite(serverAtSend)
    || deadlineServer === null || !Number.isFinite(deadlineServer)) return null;
  const mapped = requestStart + deadlineServer - serverAtSend;
  return Math.min(earlier ?? mapped, mapped);
}

export function currentFrameVisible(input: {
  connected: boolean; current: boolean; now: number;
  deadline: number | null; frame: FrameIdentity | null;
  decodedKey: string | null;
}): boolean {
  return Boolean(input.connected && input.current && input.frame
    && input.deadline !== null && input.now < input.deadline
    && input.decodedKey === frameKey(input.frame));
}

export function audioRelation(
  frame: FrameIdentity | null, audio: AudioIdentity | null,
): 'none' | 'current' | 'recent' | 'unconfirmed' {
  if (!audio) return 'none';
  if (!frame || audio.session !== frame.session
    || audio.sourceEpoch !== frame.sourceEpoch
    || !Number.isSafeInteger(audio.sourceSeq)) return 'unconfirmed';
  return audio.sourceSeq === frame.seq ? 'current'
    : audio.sourceSeq! < frame.seq ? 'recent' : 'unconfirmed';
}

export function displayAudioRelation(
  frame: FrameIdentity | null, audio: AudioIdentity | null, currentVisible: boolean,
): 'none' | 'current' | 'recent' | 'unconfirmed' {
  const relation = audioRelation(frame, audio);
  return relation === 'current' && !currentVisible ? 'recent' : relation;
}
