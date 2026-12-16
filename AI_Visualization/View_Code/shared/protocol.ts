import { z } from 'zod';

const id = z
  .string()
  .min(1)
  .max(96)
  .regex(/^[a-zA-Z0-9_.:-]+$/)
  .refine(
    (value) => !['__proto__', 'prototype', 'constructor'].includes(value),
    'ID 不允许使用保留名称',
  );
const short = z.string().min(1).max(160);
const time = z.string().datetime({ offset: true });
const nonnegative = z.number().finite().nonnegative();
const point = z.tuple([z.number().finite(), z.number().finite()]);
const normalized = z.number().min(0).max(1);
const pixel = z.tuple([z.number().int().nonnegative(), z.number().int().nonnegative()]);
const box = z
  .tuple([normalized, normalized, normalized, normalized])
  .refine(
    ([x, y, w, h]) => x + w <= 1.001 && y + h <= 1.001 && w > 0 && h > 0,
    'box 必须为画面范围内的 [x, y, width, height]',
  );

export const modeSchema = z.enum(['navigation', 'vision', 'companion', 'assistance']);
export const sessionSchema = z
  .object({
    sessionId: id,
    label: short,
    mode: z.enum(['live', 'replay', 'test']),
  })
  .strict();

const envelope = {
  version: z.literal(1),
  sessionId: id,
  sourceId: id,
  seq: z.number().int().nonnegative(),
  at: time,
};
const taskId = id;

export const eventSchema = z.discriminatedUnion('type', [
  z
    .object({
      ...envelope,
      type: z.literal('heartbeat'),
      data: z
        .object({
          role: z.enum(['glasses', 'compute', 'app', 'cloud']),
          name: short,
          status: z.enum(['starting', 'ready', 'degraded']),
          battery: z.number().min(0).max(100).optional(),
          temperatureC: z.number().finite().min(-50).max(150).optional(),
          network: z.enum(['offline', 'wifi', 'cellular', 'ethernet', 'usb']).optional(),
          detail: z.string().max(300).optional(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('task'),
      data: z
        .object({
          taskId,
          mode: modeSchema,
          status: z.enum(['starting', 'active', 'paused', 'completed', 'failed']),
          executor: short,
          title: short,
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('navigation'),
      data: z
        .object({
          taskId,
          status: z.enum([
            'locating',
            'guiding',
            'searching',
            'detouring',
            'paused',
            'arrived',
            'lost',
          ]),
          destination: short,
          crs: z.enum(['WGS84', 'GCJ02', 'LOCAL']),
          route: z.array(point).max(3000),
          position: point.optional(),
          accuracyMeters: nonnegative.optional(),
          remainingMeters: nonnegative.optional(),
          headingDegrees: z.number().min(0).max(360).optional(),
          referenceEpoch: z.number().int().nonnegative().optional(),
          sourceFrameId: id.optional(),
          sourceRef: short.optional(), sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
          sourceTimestampMs: nonnegative.optional(), sourceClock: short.optional(),
          stage: short,
          steps: z
            .array(
              z
                .object({
                  label: short,
                  status: z.enum(['pending', 'active', 'done', 'blocked']),
                })
                .strict(),
            )
            .max(12)
            .default([]),
        })
        .strict()
        .superRefine((data, ctx) => {
          if (data.crs !== 'LOCAL') {
            const points = [...data.route, ...(data.position ? [data.position] : [])];
            if (points.some(([lng, lat]) => Math.abs(lng) > 180 || Math.abs(lat) > 90)) {
              ctx.addIssue({
                code: z.ZodIssueCode.custom,
                message: '经纬度越界，坐标顺序为 [经度, 纬度]',
              });
            }
          }
        }),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('spatial'),
      data: z.object({
        taskId, sourceRef: short, sourceFrameId: id.optional(),
        sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
        evidenceMode: z.enum(['live', 'recorded', 'synthetic']),
        verdict: z.enum(['通过候选', '绕行候选', '暂停', '空间不足', '受阻', '未知']),
        reason: short, observedWidthM: nonnegative.nullable(),
        edgeDistanceM: nonnegative.nullable(),
        requiredWidthM: nonnegative.nullable(),
        bodySource: short, nearM: nonnegative.nullable(), farM: nonnegative.nullable(),
        coordinateFrame: short, referenceEpoch: z.number().int().nonnegative().optional(),
        sourceRemainingMs: z.number().min(0).max(500).optional(),
        developmentDecision: z.object({
          schema: z.literal('spatial-development-decision.v1'),
          action: z.enum(['advance', 'detour_left', 'detour_right', 'wait', 'observe']),
          synthetic: z.boolean(), actionableInReplay: z.boolean(),
          movementPermission: z.literal(false),
          sessionId: id, sourceFrameId: id, poseSourceFrameId: id,
          referenceEpoch: z.number().int().nonnegative(),
          coordinateFrame: z.literal('task_ground_x_left_z_forward'),
          ageOrigin: z.enum(['offline_injected', 'host_monotonic']),
          validUntilMonotonicS: z.number().finite().nullable(),
          pathObservedUntilMonotonicS: z.number().finite().nullable(),
          evaluationMonotonicS: z.number().finite(),
          taskSource: short, bodySource: short, groundSource: short,
          scope: z.object({
            xMinM: z.number().finite(), xMaxM: z.number().finite(),
            zMinM: z.number().finite(), zMaxM: z.number().finite(),
            cellM: z.number().positive().finite(), source: short, cellSource: short,
          }).strict(),
          candidatePathXZ: z.array(point).max(500).nullable(),
          pathLengthM: nonnegative.nullable(),
        }).strict().optional(),
      }).strict(),
    }).strict(),
  z
    .object({
      ...envelope,
      type: z.literal('bodyProfile'),
      data: z.object({
        taskId, sourceRef: short, status: z.enum(['ready_for_spatial_review', 'unavailable']),
        widthCm: nonnegative.nullable(), depthCm: nonnegative.nullable(),
        safetyMarginCm: nonnegative.nullable(), conditionId: short.nullable(),
        reasons: z.array(short).max(16), sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
        exportedAt: time, recordIds: z.array(id).max(8), validUntil: time.nullable(),
      }).strict(),
    }).strict(),
  z
    .object({
      ...envelope,
      type: z.literal('pose'),
      data: z.object({
        taskId, sourceRef: short, sourceFrameId: id,
        tracking: z.enum(['initializing', 'tracking', 'lost']),
        referenceEpoch: z.number().int().nonnegative(), reason: short,
        coordinateFrame: short, sourceRemainingMs: z.number().min(0).max(700).optional(),
        transform: z.array(z.array(z.number().finite()).length(4)).length(4).nullable().optional(),
        sourceCapture: short.optional(), sourceRunId: id.optional(),
        sourceSessionId: id.optional(), sourceStreamId: id.optional(),
        captureTimestampMs: nonnegative.optional(), depthTimestampMs: nonnegative.optional(),
        captureClock: short.optional(),
        sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
      }).strict(),
    }).strict(),
  z
    .object({
      ...envelope,
      type: z.literal('guidance'),
      data: z.object({
        taskId, eventId: id, sourceRef: short,
        state: z.enum(['generated', 'queued', 'started', 'completed', 'cancel_requested',
          'cancelled', 'cancel_unknown', 'failed', 'dropped_stale']),
        text: z.string().max(2000).optional(), reason: short.optional(),
        utteranceId: id.optional(), segmentIndex: z.number().int().nonnegative().optional(),
        occurredMonotonicMs: nonnegative.optional(), requestId: id.optional(),
        evidenceMode: short.optional(), producerRole: short.optional(),
      }).strict(),
    }).strict(),
  z
    .object({
      ...envelope,
      type: z.literal('perception'),
      data: z
        .object({
          taskId,
          frameId: id,
          objects: z
            .array(
              z
                .object({
                  id,
                  label: short,
                  kind: z.enum(['path', 'obstacle', 'stairs', 'target', 'text', 'unknown']),
                  box: box.optional(),
                  polygon: z
                    .array(z.tuple([normalized, normalized]))
                    .min(3)
                    .max(64)
                    .optional(),
                  distanceMeters: nonnegative.optional(),
                  classId: z.number().int().nonnegative().optional(),
                  confidence: z.number().min(0).max(1).optional(),
                  boxPixels: z.tuple([nonnegative, nonnegative, nonnegative, nonnegative]).optional(),
                  contoursPixels: z.array(z.array(pixel).min(1).max(4000)).max(32).optional(),
                  geometryStatus: short.optional(),
                  classStatus: short.optional(),
                  trackStatus: short.optional(),
                  association: short.optional(),
                  observations: z.number().int().positive().optional(),
                })
                .strict(),
            )
            .max(50),
          severity: z.enum(['info', 'caution', 'stop', 'uncertain']),
          summary: z.string().min(1).max(600),
          evidence: z.array(z.string().max(300)).max(8),
          nextAction: z.string().max(400).optional(),
          sourceRemainingMs: z.number().finite().min(0).max(300).optional(),
          sourceSchema: z.literal('object-observations.v1').optional(),
          sourceRunId: id.optional(),
          sourceFrameNumber: z.number().int().nonnegative().optional(),
          sourcePtsS: nonnegative.optional(),
          sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('dialogue'),
      data: z
        .object({
          taskId,
          messageId: id,
          speaker: z.enum(['user', 'assistant', 'volunteer']),
          text: z.string().min(1).max(6000),
          status: z.enum(['partial', 'final']),
          displayAllowed: z.boolean(),
          frameId: id.optional(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('speech'),
      data: z
        .object({
          taskId,
          utteranceId: id,
          text: z.string().min(1).max(2000),
          purpose: z.enum(['navigation', 'vision', 'companion', 'assistance', 'system']),
          displayAllowed: z.boolean(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('playback'),
      data: z
        .object({
          taskId,
          utteranceId: id,
          state: z.enum(['started', 'completed', 'interrupted', 'failed']),
          output: z.enum(['glasses', 'app']),
          detail: z.string().max(300).optional(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('assistance'),
      data: z
        .object({
          taskId,
          requestId: id,
          status: z.enum(['idle', 'matching', 'ringing', 'connected', 'ended', 'failed']),
          volunteerAlias: short.optional(),
          endpoint: z.enum(['glasses', 'app']).optional(),
          videoSharing: z.boolean(),
          audioConnected: z.boolean(),
          detail: z.string().max(600).optional(),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('help'),
      data: z
        .object({
          taskId,
          kind: z.enum(['sos', 'contact', 'report']),
          status: z.enum(['idle', 'requested', 'connecting', 'acknowledged', 'failed', 'ended']),
          title: short,
          detail: z.string().max(600),
        })
        .strict(),
    })
    .strict(),
  z
    .object({
      ...envelope,
      type: z.literal('metrics'),
      data: z
        .object({
          models: z
            .array(
              z
                .object({
                  name: short,
                  version: short.optional(),
                  provider: short,
                  location: z.enum(['glasses', 'compute', 'app', 'cloud']),
                  purpose: short,
                  status: z.enum(['loading', 'ready', 'error', 'stopped']),
                  latencyMs: nonnegative.optional(),
                })
                .strict(),
            )
            .max(12),
          captureFps: nonnegative.max(240).optional(),
          inferenceFps: nonnegative.max(240).optional(),
          firstAudioMs: nonnegative.optional(),
          perceptionMs: nonnegative.optional(),
          uptimeSeconds: nonnegative.optional(),
          note: z.string().max(500).optional(),
        })
        .strict(),
    })
    .strict(),
]);

export const frameSchema = z
  .object({
    ...envelope,
    frameId: id,
    taskId,
    width: z.number().int().min(1).max(4096),
    height: z.number().int().min(1).max(4096),
    mimeType: z.enum(['image/jpeg', 'image/png']),
    dataBase64: z.string().min(8).max(4_200_000),
    displayAllowed: z.literal(true),
    sourceRunId: id.optional(), sourceSessionId: id.optional(),
    sourceStreamId: id.optional(), sourcePtsS: nonnegative.optional(),
    sourceClock: short.optional(), sourceHash: z.string().regex(/^[a-f0-9]{64}$/).optional(),
  })
  .strict();

export type Event = z.infer<typeof eventSchema>;
export type Session = z.infer<typeof sessionSchema> & { startedAt: string };
export type FrameInput = z.infer<typeof frameSchema>;
export type Frame = Omit<FrameInput, 'dataBase64'> & { receivedAt: string; url: string };
export type Mode = z.infer<typeof modeSchema>;
export type DataOf<T extends Event['type']> = Extract<Event, { type: T }>['data'];
export type Stamped<T> = T & { at: string; receivedAt: string; sourceId: string; validUntil?: string | null };
export type Speech = Stamped<DataOf<'speech'>> & {
  playback?: Stamped<DataOf<'playback'>>;
};

export interface Snapshot {
  protocolVersion: 1;
  revision: number;
  serverAt: string;
  session: Session | null;
  sources: Record<string, Stamped<DataOf<'heartbeat'>>>;
  task: Stamped<DataOf<'task'>> | null;
  frame: Frame | null;
  navigation: Stamped<DataOf<'navigation'>> | null;
  perception: Stamped<DataOf<'perception'>> | null;
  spatial: Stamped<DataOf<'spatial'>> | null;
  bodyProfile: Stamped<DataOf<'bodyProfile'>> | null;
  pose: Stamped<DataOf<'pose'>> | null;
  guidance: Stamped<DataOf<'guidance'>> | null;
  guidanceHistory: Stamped<DataOf<'guidance'>>[];
  dialogue: Stamped<DataOf<'dialogue'>>[];
  speech: Speech[];
  assistance: Stamped<DataOf<'assistance'>> | null;
  help: Stamped<DataOf<'help'>>[];
  metrics: Stamped<DataOf<'metrics'>> | null;
  activity: { id: number; at: string; type: string; label: string }[];
  counters: { accepted: number; rejected: number; frames: number };
}

export function emptySnapshot(): Snapshot {
  return {
    protocolVersion: 1,
    revision: 0,
    serverAt: new Date().toISOString(),
    session: null,
    sources: {},
    task: null,
    frame: null,
    navigation: null,
    perception: null,
    spatial: null,
    bodyProfile: null,
    pose: null,
    guidance: null,
    guidanceHistory: [],
    dialogue: [],
    speech: [],
    assistance: null,
    help: [],
    metrics: null,
    activity: [],
    counters: { accepted: 0, rejected: 0, frames: 0 },
  };
}

export const SOURCE_TIMEOUT_MS = 10_000;
export const FRAME_TIMEOUT_MS = 3_000;
export const RESULT_TIMEOUT_MS = 3_000;
export const PERCEPTION_MAX_AGE_MS = 300;
