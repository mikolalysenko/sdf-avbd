// Play saved samples at a fixed fraction of simulation time. Never
// interpolate across frames, which can hide a rapid change of direction.
export function replay({ seek, play, last, hz, speed, draw }) {
  seek.max = last;
  let animation = null;
  function pause() {
    if (animation != null) cancelAnimationFrame(animation);
    animation = null;
    play.textContent = seek.valueAsNumber === last ? 'Replay' : 'Play';
  }
  play.onclick = () => {
    if (animation != null) return pause();
    const first = seek.valueAsNumber === last ? 0 : seek.valueAsNumber;
    const start = performance.now();
    play.textContent = 'Pause';
    const advance = now => {
      const elapsed = Math.max(0, now - start);
      const i = Math.min(last, first + Math.floor(elapsed * hz * speed / 1000));
      if (i !== seek.valueAsNumber) draw(i);
      if (i === last) pause();
      else animation = requestAnimationFrame(advance);
    };
    advance(start);
  };
  seek.oninput = () => { draw(seek.valueAsNumber); pause(); };
  const visibility = () => { if (document.hidden) pause(); };
  document.addEventListener('visibilitychange', visibility);
  draw(last);
  pause();
  return () => {
    pause();
    document.removeEventListener('visibilitychange', visibility);
  };
}
