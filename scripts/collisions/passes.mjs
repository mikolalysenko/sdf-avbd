// Instrument step_batch in a measurement run only. The CLI and browser still
// use the same unmodified modules. Splitting a pass adds overhead, so these
// timings must be kept separate from the official whole-step measurements.
function replace(object, method, implementation) {
  return new Proxy(object, {
    get(target, key) {
      if (key === method) return implementation;
      const value = target[key];
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
}

// As in bench_solver.mjs, carry over the active bindings, including offsets,
// when opening a pass. The observer never replaces or skips a dispatch.
export function observeSteps(engine, { stage, timing, after }) {
  const device = engine.device;
  let ticks = 0;
  engine.device = replace(device, 'createCommandEncoder', options => {
    const encoder = device.createCommandEncoder(options);
    if (options?.label !== 'step_batch') return encoder;
    return replace(encoder, 'beginComputePass', desc => {
      if (desc.timestampWrites) throw Error('Turn off whole-step timestamps when observing stages');
      const tick = ++ticks;
      const groups = [];
      let pass, current;
      const close = () => {
        if (!pass) return;
        pass.end();
        after?.(encoder, current, tick);
      };
      return {
        setPipeline(pipeline) {
          const name = stage(pipeline.label, tick);
          if (current !== name) {
            close();
            current = name;
            pass = encoder.beginComputePass(timing?.(name, tick));
            groups.forEach(args => pass.setBindGroup(...args));
          }
          pass.setPipeline(pipeline);
        },
        setBindGroup(...args) { groups[args[0]] = args; pass.setBindGroup(...args); },
        dispatchWorkgroups(...args) { pass.dispatchWorkgroups(...args); },
        dispatchWorkgroupsIndirect(...args) { pass.dispatchWorkgroupsIndirect(...args); },
        end: close,
      };
    });
  });
  return () => {
    engine.device = device;
    if (engine.overflowReplays || ticks !== engine.stepIndex * engine.substeps) {
      throw Error('Unexpected replay or tick count, discard this recording');
    }
  };
}
