<script lang="ts">
  import InputSetup from './ui/screens/InputSetup.svelte';

  // One AudioContext for the whole app: every timestamp is AudioContext time.
  // latencyHint 'interactive' asks for the smallest output buffer.
  let ctx = $state<AudioContext | null>(null);

  function begin() {
    ctx = new AudioContext({ latencyHint: 'interactive', sampleRate: 48000 });
  }
</script>

<main>
  <h1>Piano Learn</h1>
  {#if ctx}
    <InputSetup {ctx} />
  {:else}
    <!-- Browsers require a user gesture before audio can start. -->
    <button class="start" onclick={begin}>Start</button>
  {/if}
</main>

<style>
  :global(body) {
    margin: 0;
    font-family: system-ui, sans-serif;
    background: #121212;
    color: #eee;
  }
  main {
    max-width: 1200px;
    margin: 0 auto;
    padding: 1rem 1.5rem;
  }
  .start {
    font-size: 1.25rem;
    padding: 0.75rem 2rem;
  }
</style>
