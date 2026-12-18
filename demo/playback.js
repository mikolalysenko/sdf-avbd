// Choose how many fixed steps to submit together in the live demo. A batch
// includes a browser round trip. A single long queue wait can drive a mean
// cost high enough to lock playback into one round trip per step.
export class PlaybackBudget {
  constructor() {
    this.reset(0);
  }

  reset(numBodies) {
    this.steps = numBodies > 20000 ? 2 : 8;
    this.samples = [];
  }

  observe(perStepMs) {
    if (!(perStepMs > 0)) return;
    const times = this.samples;
    times.push(perStepMs);
    if (times.length > 8) times.shift();

    // Aim for about 25 ms of GPU work per batch using the lower quartile
    // of recent wall times. Keep reporting the full wall times in the HUD.
    const sorted = [...times].sort((a, b) => a - b);
    const typical = sorted[Math.floor(times.length / 4)];
    // If the cost jumps for two batches in a row, limit the next batch
    // to 100 ms at that rate, even before the short history catches up.
    const recent = Math.min(perStepMs, times.at(-2) ?? perStepMs);
    const limit = Math.floor(Math.min(25 / typical, 100 / recent));
    this.steps = Math.max(1, Math.min(limit, 2 * this.steps));
  }
}
