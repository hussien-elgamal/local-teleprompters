export const SAMPLE_SCRIPT_NAME = 'Welcome to the Local Teleprompter';

export const SAMPLE_SCRIPT_CONTENT = `Hello, and welcome to the Local Teleprompter.

This is a demo of a voice-driven teleprompter, powered by a local NVIDIA Nemotron speech-streaming model running on your own machine. As I speak, the script you are reading scrolls forward automatically, keeping my current word right on the reading line near the top of the screen.

There is no language model and no text to speech in this pipeline. The agent listens, transcribes, and does nothing else. Every word you see lit up here came from a model running locally — no audio leaves this machine for transcription.

If I stumble on a word, the prompter keeps moving. If I skip a sentence entirely, the tracker notices and jumps ahead to catch up with me. And if I pause, the cursor freezes in place until I start reading again.

Go ahead, write your own script, paste something from Markdown, and try reading it out loud. That is the whole demo. Thanks for watching.`;
