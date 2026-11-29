const FRAME_SIZE = Math.round(sampleRate * 0.01)
const PRE_ROLL_SIZE = 25 * FRAME_SIZE
const MIN_SPEECH_FRAMES = 50
const MAX_CLIP_SIZE = Math.floor(sampleRate * 6 / FRAME_SIZE) * FRAME_SIZE
const SIMULTANEOUS_MAX_CLIP_SIZE = 750 * FRAME_SIZE
const CLAUSE_HUNT_START = 420 * FRAME_SIZE

class VadProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    this.frame = new Int16Array(FRAME_SIZE)
    this.preRoll = new Int16Array(PRE_ROLL_SIZE)
    this.clip = new Int16Array(SIMULTANEOUS_MAX_CLIP_SIZE)
    this.mode = 'off'
    this.port.onmessage = ({ data }) => {
      if (this.generation !== data.generation) this.reset()
      this.generation = data.generation
      this.mode = data.mode
      this.simultaneous = this.mode === 'simultaneous'
      this.preRollLimit = this.simultaneous ? PRE_ROLL_SIZE : 24 * FRAME_SIZE
      this.clipLimit = this.simultaneous ? SIMULTANEOUS_MAX_CLIP_SIZE : MAX_CLIP_SIZE
      this.threshold = 0.054 - 0.0005 * data.sensitivity
    }
  }

  reset() {
    this.frameLength = 0
    this.energy = 0
    this.preRollLength = 0
    this.preRollCursor = 0
    this.clipLength = 0
    this.leadingSamples = 0
    this.speechFrames = 0
    this.quietFrames = 0
    this.recording = false
    this.continuation = false
  }

  process(inputs) {
    const samples = inputs[0]?.[0]
    if (this.mode === 'off' || !samples) return true
    // The output stays silent. Only the PCM sent to the presenter contains mic audio.
    for (const sample of samples) {
      this.frame[this.frameLength++] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767)
      this.energy += sample * sample
      if (this.frameLength === FRAME_SIZE) {
        this.frameLength = 0
        const voiced = this.energy >= this.threshold ** 2 * FRAME_SIZE
        this.energy = 0
        this.collect(voiced)
        if (this.mode === 'off') break
      }
    }
    return true
  }

  collect(voiced) {
    if (!this.recording && voiced) {
      const start = (this.preRollCursor - this.preRollLength + PRE_ROLL_SIZE) % PRE_ROLL_SIZE
      const end = Math.min(start + this.preRollLength, PRE_ROLL_SIZE)
      this.clip.set(this.preRoll.subarray(start, end))
      this.clip.set(this.preRoll.subarray(0, this.preRollLength - (end - start)), end - start)
      this.clipLength = this.preRollLength
      this.leadingSamples = this.preRollLength
      this.recording = true
      this.port.postMessage({ type: 'speech', generation: this.generation })
    }
    if (this.recording) {
      this.speechFrames += Number(voiced)
      this.quietFrames = voiced ? 0 : this.quietFrames + 1
      this.clip.set(this.frame, this.clipLength)
      this.clipLength += FRAME_SIZE
      const clauseHunt = this.simultaneous && this.clipLength - this.leadingSamples >= CLAUSE_HUNT_START
      const silenceFrames = this.simultaneous ? (clauseHunt ? 22 : 65) : 70
      const paused = this.quietFrames >= silenceFrames
      const atLimit = this.clipLength === this.clipLimit
      if (paused || atLimit) {
        // A tail after a hard cut belongs to the speech that already met the minimum.
        const accepted = this.speechFrames >= MIN_SPEECH_FRAMES || (this.continuation && this.speechFrames > 0)
        const continues = atLimit && !paused && (this.mode !== 'single' || !accepted)
        this.finish(accepted, continues)
        if (clauseHunt && paused) {
          // Reuse the quiet part of the breath as pre-roll without repeating the last syllable.
          this.preRollLength = Math.min(this.preRollLength, (silenceFrames - 1) * FRAME_SIZE)
        }
      }
    }
    if (this.mode !== 'off') {
      this.preRoll.set(this.frame, this.preRollCursor)
      this.preRollCursor = (this.preRollCursor + FRAME_SIZE) % PRE_ROLL_SIZE
      this.preRollLength = Math.min(this.preRollLength + FRAME_SIZE, this.preRollLimit)
    }
  }

  finish(accepted, continues) {
    if (accepted) {
      const pcm = this.clip.slice(0, this.clipLength).buffer
      this.port.postMessage({ type: 'phrase', pcm, continues, generation: this.generation }, [pcm])
      if (this.mode === 'single') this.mode = 'off'
    } else {
      this.port.postMessage({
        type: 'discard', continues, retry: !this.continuation, generation: this.generation,
      })
    }
    this.recording = continues
    this.continuation = continues && (accepted || this.continuation)
    this.clipLength = 0
    this.leadingSamples = 0
    this.speechFrames = 0
    if (!continues) this.quietFrames = 0
  }
}

registerProcessor('clearstage-vad', VadProcessor)
