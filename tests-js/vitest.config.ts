import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    environment: 'node',
    include: ['**/*.test.ts', '**/*.test.mjs'],
    // bundle-smoke-metadata.test.mjs's channel-smoke case spawns 3 real
    // node child processes (spawnSync) in one test. The whole JS&TS job
    // used to run on a 32-core self-hosted pool that was never actually
    // registered to this org (t_fb3e324e); retargeted to ubuntu-latest
    // (4 vCPU), the same test can lose the default 15s budget to ordinary
    // scheduling contention from the other ~40 files vitest runs alongside
    // it, with no change to the test or the code it exercises
    // (t_0344e33a). apps/desktop/vitest.config.ts already runs its
    // heavier project at 30s for the same reason; match that here instead
    // of tuning one test's timeout by hand.
    testTimeout: 30_000,
  },
})
