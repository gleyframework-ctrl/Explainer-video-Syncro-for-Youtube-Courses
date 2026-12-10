import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const GEMINI_MODEL = 'gemini-4-hydrogen';

class GeminiRouteError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) {
    throw new GeminiRouteError(
      500,
      'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function parseJsonScenes(rawText: string | undefined, expectedCount: number): Array<Record<string, unknown>> {
  const text = String(rawText || '').trim();
  if (!text) {
    throw new GeminiRouteError(502, 'Gemini returned an empty response.');
  }
  const cleaned = text.replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    throw new GeminiRouteError(502, `Gemini returned invalid JSON (expected ${expectedCount} scenes).`);
  }
  if (Array.isArray(parsed)) return parsed as Array<Record<string, unknown>>;
  if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { scenes?: unknown[] }).scenes)) {
    return (parsed as { scenes: Array<Record<string, unknown>> }).scenes;
  }
  throw new GeminiRouteError(502, `Unexpected JSON structure from Gemini (expected ${expectedCount} scenes).`);
}

function extractUpstreamError(err: unknown): { status: number; message: string } {
  if (err instanceof GeminiRouteError) {
    return { status: err.status, message: err.message };
  }
  const e = err as { status?: number; statusCode?: number; message?: string };
  const status = Number(e?.status || e?.statusCode || 500);
  const rawMsg = String(e?.message || 'Gemini request failed.');
  if (status === 400 && /API_KEY_INVALID|API key not valid/i.test(rawMsg)) {
    return { status: 400, message: 'Server GEMINI_API_KEY is invalid. Check Settings > Secrets.' };
  }
  if (status === 403 || /PERMISSION_DENIED/i.test(rawMsg)) {
    return { status: 403, message: 'Server GEMINI_API_KEY permission denied. Check Settings > Secrets.' };
  }
  if (status === 429 || /RESOURCE_EXHAUSTED/i.test(rawMsg)) {
    return { status: 429, message: 'Gemini rate limit or quota reached (429). Retry shortly or check Settings > Secrets.' };
  }
  return { status: status >= 400 && status < 600 ? status : 500, message: rawMsg };
}

async function withRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const status = Number((err as { status?: number })?.status || 0);
      const isTransient = status === 503 || status === 504 || status === 429;
      if (!isTransient || attempt === maxAttempts) break;
      await new Promise((r) => setTimeout(r, 600 * attempt));
    }
  }
  throw lastErr;
}

interface SceneInput {
  index: number;
  startTime?: number;
  endTime?: number;
  duration?: number;
  originalText?: string;
  captionText?: string;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '40mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean((process.env.GEMINI_API_KEY || '').trim()),
    });
  });

  app.post('/api/gemini/extract-transcript', async (req: Request, res: Response) => {
    try {
      const {
        scenes,
        keyframeDataUrls,
        videoBase64,
        videoMimeType,
        audioBase64,
        audioMimeType,
      } = (req.body || {}) as {
        scenes?: SceneInput[];
        keyframeDataUrls?: string[];
        videoBase64?: string | null;
        videoMimeType?: string | null;
        audioBase64?: string | null;
        audioMimeType?: string | null;
      };

      if (!Array.isArray(scenes) || scenes.length === 0) {
        return res.status(400).json({ error: 'Request must include a non-empty scenes array.' });
      }

      const ai = getGeminiClient();
      const sceneManifest = scenes.map((s) => ({
        index: Number(s.index),
        startTime: Number(Number(s.startTime || 0).toFixed(1)),
        endTime: Number(Number(s.endTime || 0).toFixed(1)),
        duration: Number(Number(s.duration || 0).toFixed(1)),
      }));

      const promptText =
        `You are transcribing the exact spoken narration of an explainer video split into ${scenes.length} timestamped visual scenes.\n` +
        `Scenes:\n${JSON.stringify(sceneManifest)}\n\n` +
        `Listen closely to the audio and inspect the visual frames. For every scene index 1..${scenes.length}, return the clean spoken transcript for that scene window (natural sentences without speaker labels or timestamps).\n` +
        `Return ONLY valid JSON: {"scenes":[{"index":1,"originalText":"..."}]}`;

      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
      if (videoBase64 && videoMimeType) {
        parts.push({ inlineData: { mimeType: String(videoMimeType), data: String(videoBase64) } });
      } else {
        if (audioBase64 && audioMimeType) {
          parts.push({ text: 'Full extracted spoken audio track for exact transcription:' });
          parts.push({ inlineData: { mimeType: String(audioMimeType), data: String(audioBase64) } });
        }
        if (Array.isArray(keyframeDataUrls)) {
          keyframeDataUrls.forEach((dataUrl, idx) => {
            if (typeof dataUrl !== 'string') return;
            const b64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
            if (b64) {
              parts.push({ text: `Scene ${idx + 1} visual frame:` });
              parts.push({ inlineData: { mimeType: 'image/jpeg', data: b64 } });
            }
          });
        }
      }
      parts.push({ text: promptText });

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: { parts },
          config: {
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                scenes: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      index: { type: Type.INTEGER },
                      originalText: { type: Type.STRING },
                    },
                    required: ['index', 'originalText'],
                  },
                },
              },
              required: ['scenes'],
            },
          },
        })
      );

      const parsedScenes = parseJsonScenes(response.text, scenes.length);
      return res.json({ scenes: parsedScenes });
    } catch (err) {
      const { status, message } = extractUpstreamError(err);
      return res.status(status).json({ error: message });
    }
  });

  app.post('/api/gemini/tashkeel', async (req: Request, res: Response) => {
    try {
      const { scenes, language } = (req.body || {}) as {
        scenes?: SceneInput[];
        language?: string;
      };

      if (!Array.isArray(scenes) || scenes.length === 0) {
        return res.status(400).json({ error: 'Request must include a non-empty scenes array.' });
      }

      const ai = getGeminiClient();

      const systemInstruction =
        `You are an expert Arabic & Maghrebi/Darija computational linguist and TTS phonetic tuner.\n` +
        `Your ONLY job is to convert each scene's clean captionText into a fully tuned spoken pronunciation script (ttsText).\n` +
        `STRICT RULES:\n` +
        `1. Preserve the EXACT dialect (e.g., Moroccan Darija, Modern Standard Arabic, Gulf, Egyptian, etc.) and exact word choices. NEVER translate, summarize, paraphrase, add words, or remove words.\n` +
        `2. Add full, accurate Arabic diacritics (Tashkeel: Fatha َ , Damma ُ , Kasra ِ , Sukun ْ , Shadda ّ , Tanween ً ٌ ٍ ) on every verb, conjugation ending (exact tense, person, gender, active/passive voice, mood), preposition, and ambiguous noun so TTS pronounces every word unmistakably.\n` +
        `3. Transliterate embedded English technical terms, product names, or acronyms (e.g., AI, API, n8n, SaaS, CRM, Workflow) into clear phonetic Arabic script with Tashkeel so the voice never stumbles on mixed-script text.\n` +
        `4. Preserve clean breathing punctuation (، . ؟ !) and keep empty scenes empty.\n` +
        `5. Return ONLY valid JSON: {"scenes":[{"index":1,"ttsText":"..."}]}`;

      const manifest = scenes.map((s) => ({
        index: Number(s.index),
        captionText: String(s.captionText ?? s.originalText ?? '').trim(),
      }));

      const userPrompt =
        `Language hint: ${language || 'ar'}.\n` +
        `Process these ${manifest.length} scene captions into ttsText:\n` +
        JSON.stringify(manifest);

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: userPrompt,
          config: {
            systemInstruction,
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                scenes: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      index: { type: Type.INTEGER },
                      ttsText: { type: Type.STRING },
                    },
                    required: ['index', 'ttsText'],
                  },
                },
              },
              required: ['scenes'],
            },
          },
        })
      );

      const parsedScenes = parseJsonScenes(response.text, scenes.length);
      return res.json({ scenes: parsedScenes });
    } catch (err) {
      const { status, message } = extractUpstreamError(err);
      return res.status(status).json({ error: message });
    }
  });

  app.post('/api/gemini/proofread', async (req: Request, res: Response) => {
    try {
      const { scenes, keyframeDataUrls, language } = (req.body || {}) as {
        scenes?: SceneInput[];
        keyframeDataUrls?: string[];
        language?: string;
      };

      if (!Array.isArray(scenes) || scenes.length === 0) {
        return res.status(400).json({ error: 'Request must include a non-empty scenes array.' });
      }

      const ai = getGeminiClient();
      const manifest = scenes.map((s) => ({
        index: Number(s.index),
        text: String(s.originalText || '').trim(),
      }));

      const promptText =
        `You are proofreading an automatic speech-to-text transcript (${language || 'auto'}) across ${scenes.length} video slides.\n` +
        `Fix ONLY ASR misspellings, homophone typos (e.g., Arabic hamzas/taa-marbuta/wrong domain terms), accidental immediate word duplicates, and missing punctuation (commas, periods) while keeping exact meaning, wording, and scene numbering.\n` +
        `Use the slide visuals if helpful for exact terminology spelling. Keep blank scenes blank.\n` +
        `Input scenes:\n${JSON.stringify(manifest)}\n` +
        `Return ONLY valid JSON: {"scenes":[{"index":1,"originalText":"..."}]}`;

      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
      if (Array.isArray(keyframeDataUrls)) {
        keyframeDataUrls.slice(0, 18).forEach((dataUrl, idx) => {
          if (typeof dataUrl !== 'string') return;
          const b64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
          if (b64) {
            parts.push({ text: `Slide ${idx + 1}:` });
            parts.push({ inlineData: { mimeType: 'image/jpeg', data: b64 } });
          }
        });
      }
      parts.push({ text: promptText });

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: { parts },
          config: {
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                scenes: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      index: { type: Type.INTEGER },
                      originalText: { type: Type.STRING },
                    },
                    required: ['index', 'originalText'],
                  },
                },
              },
              required: ['scenes'],
            },
          },
        })
      );

      const parsedScenes = parseJsonScenes(response.text, scenes.length);
      return res.json({ scenes: parsedScenes });
    } catch (err) {
      const { status, message } = extractUpstreamError(err);
      return res.status(status).json({ error: message });
    }
  });

  app.post('/api/gemini/analyze-voice', async (req: Request, res: Response) => {
    try {
      const { audioBase64, audioMimeType, language, acousticStats } = (req.body || {}) as {
        audioBase64?: string;
        audioMimeType?: string;
        language?: string;
        acousticStats?: {
          medianF0?: number;
          centroidHz?: number;
          cadenceHz?: number;
          sampleDur?: number;
        };
      };

      if (!audioBase64 || typeof audioBase64 !== 'string') {
        return res.status(400).json({ error: 'Request must include a voice sample audioBase64 payload.' });
      }

      const ai = getGeminiClient();
      const allowedVoices = ['Charon', 'Fenrir', 'Puck', 'Kore', 'Zephyr'] as const;
      const statsHint = acousticStats
        ? `Measured acoustic stats: median F0 pitch = ${Math.round(acousticStats.medianF0 || 0)} Hz, spectral centroid = ${Math.round(acousticStats.centroidHz || 0)} Hz, cadence = ${Number(acousticStats.cadenceHz || 0).toFixed(1)} peaks/sec.`
        : '';

      const promptText =
        `Analyze this speaker's voice sample so we can design the closest matching Gemini TTS Voice Design persona.\n` +
        `Target narration language: ${language || 'auto'}.\n` +
        `${statsHint}\n` +
        `Choose the single closest prebuilt base voice from:\n` +
        `- "Charon": Deep, calm, authoritative male baritone\n` +
        `- "Fenrir": Warm, textured, grounded male voice with chest resonance\n` +
        `- "Puck": Energetic, clear, lighter mid-range conversational voice\n` +
        `- "Kore": Warm, articulate, balanced mid-to-high female voice\n` +
        `- "Zephyr": Bright, crisp, expressive lighter female voice\n\n` +
        `Write a concise Voice Design style prompt (25-45 words) describing the speaker's exact vocal pitch register, resonance (chest/head/nasal), warmth, microphone proximity, pacing, and articulation style so Gemini TTS matches this speaker's natural delivery.\n` +
        `Return ONLY valid JSON: {"prebuiltVoiceName":"Charon","stylePrompt":"...","summary":"...","detectedGender":"male","speakingPace":"measured"}`;

      const cleanB64 = audioBase64.includes(',') ? audioBase64.split(',')[1] : audioBase64;
      const runVoiceAnalysis = (modelId: string) =>
        withRetry(() =>
          ai.models.generateContent({
            model: modelId,
            contents: {
              parts: [
                {
                  inlineData: {
                    mimeType: String(audioMimeType || 'audio/wav'),
                    data: cleanB64,
                  },
                },
                { text: promptText },
              ],
            },
            config: {
              responseMimeType: 'application/json',
              responseSchema: {
                type: Type.OBJECT,
                properties: {
                  prebuiltVoiceName: { type: Type.STRING },
                  stylePrompt: { type: Type.STRING },
                  summary: { type: Type.STRING },
                  detectedGender: { type: Type.STRING },
                  speakingPace: { type: Type.STRING },
                },
                required: ['prebuiltVoiceName', 'stylePrompt', 'summary'],
              },
            },
          })
        );

      let response;
      try {
        response = await runVoiceAnalysis('gemini-3.1-flash-lite');
      } catch {
        response = await runVoiceAnalysis(GEMINI_MODEL);
      }

      const raw = String(response.text || '').trim().replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(raw);
      } catch {
        throw new GeminiRouteError(502, 'Gemini returned invalid JSON for voice analysis.');
      }

      const rawVoice = String(parsed.prebuiltVoiceName || '').trim();
      const fallbackVoice = (acousticStats?.medianF0 || 145) < 165 ? 'Charon' : 'Kore';
      const prebuiltVoiceName = (allowedVoices as readonly string[]).includes(rawVoice)
        ? rawVoice
        : fallbackVoice;

      return res.json({
        prebuiltVoiceName,
        stylePrompt: String(parsed.stylePrompt || 'Warm, natural close-mic explainer narrator with steady cadence and crisp articulation.').trim(),
        summary: String(parsed.summary || `${prebuiltVoiceName} Matched Profile`).trim(),
        detectedGender: String(parsed.detectedGender || 'neutral').trim(),
        speakingPace: String(parsed.speakingPace || 'measured').trim(),
      });
    } catch (err) {
      const { status, message } = extractUpstreamError(err);
      return res.status(status).json({ error: message });
    }
  });

  app.post('/api/gemini/tts', async (req: Request, res: Response) => {
    try {
      const { text, voiceName, stylePrompt, language } = (req.body || {}) as {
        text?: string;
        voiceName?: string;
        stylePrompt?: string;
        language?: string;
      };

      const cleanText = String(text || '').trim();
      if (!cleanText) {
        return res.status(400).json({ error: 'Request must include non-empty text.' });
      }

      const ai = getGeminiClient();
      const allowedVoices = new Set(['Charon', 'Fenrir', 'Puck', 'Kore', 'Zephyr']);
      const safeVoice = allowedVoices.has(String(voiceName || '').trim())
        ? String(voiceName).trim()
        : 'Charon';

      const styleBits: string[] = [];
      if (stylePrompt && String(stylePrompt).trim()) {
        styleBits.push(String(stylePrompt).trim());
      }
      if (language && String(language).trim()) {
        styleBits.push(`Speak naturally in language "${String(language).trim()}" with accurate native pronunciation.`);
      }
      const combinedStyle = styleBits.join(' ').trim();

      const synthesizeWithModel = async (modelId: string, useStyleMetadata: boolean) => {
        const part: { text: string; speechMetadata?: { style: string } } = { text: cleanText };
        if (useStyleMetadata && combinedStyle) {
          part.speechMetadata = { style: combinedStyle };
        }
        return withRetry(() =>
          ai.models.generateContent({
            model: modelId,
            contents: [{ role: 'user', parts: [part] }],
            config: {
              responseModalities: ['AUDIO'],
              speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: safeVoice },
                },
              },
            },
          })
        );
      };

      let modelUsed = 'gemini-3.8-flash-tts';
      let response;
      try {
        response = await synthesizeWithModel(modelUsed, true);
      } catch (primaryErr) {
        const status = Number((primaryErr as { status?: number })?.status || 0);
        if (status === 404 || status === 400 || status === 429) {
          modelUsed = 'gemini-3.8-flash-lite-tts';
          response = await synthesizeWithModel(modelUsed, Boolean(combinedStyle));
        } else {
          throw primaryErr;
        }
      }

      const inlineAudio = response?.candidates?.[0]?.content?.parts?.[0]?.inlineData;
      const base64Audio = inlineAudio?.data;
      if (!base64Audio) {
        throw new GeminiRouteError(502, 'Gemini TTS returned no audio data.');
      }

      const wavBuffer = Buffer.from(base64Audio, 'base64');
      res.setHeader('Content-Type', inlineAudio?.mimeType || 'audio/wav');
      res.setHeader('X-Gemini-TTS-Model', modelUsed);
      res.setHeader('X-Gemini-Voice', safeVoice);
      return res.send(wavBuffer);
    } catch (err) {
      const { status, message } = extractUpstreamError(err);
      return res.status(status).json({ error: message });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    } else {
      app.use(express.static(__dirname));
      app.get('*', (_req: Request, res: Response) => {
        res.sendFile(path.join(__dirname, 'index.html'));
      });
    }
  }

  const port = Number(process.env.PORT || 3000);
  app.listen(port, '0.0.0.0', () => {
    console.log(`VoiceSync Studio server running on http://0.0.0.0:${port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
