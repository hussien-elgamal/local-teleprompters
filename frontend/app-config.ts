export interface AppConfig {
  pageTitle: string;
  pageDescription: string;
  companyName: string;

  logo: string;
  logoDark?: string;
  accent?: string;
  accentDark?: string;

  /** Required to dispatch the teleprompter agent into the room. */
  agentName?: string;

  /** LiveKit Cloud Sandbox configuration (optional, for hosted demos). */
  sandboxId?: string;
}

export const APP_CONFIG_DEFAULTS: AppConfig = {
  companyName: 'LiveKit',
  pageTitle: 'Local Teleprompter',
  pageDescription:
    'A voice-driven teleprompter powered by a local Nemotron speech-streaming model.',

  logo: '/lk-logo.svg',
  logoDark: '/lk-logo-dark.svg',
  accent: '#002cf2',
  accentDark: '#1fd5f9',

  agentName: process.env.AGENT_NAME ?? 'local-teleprompter',

  sandboxId: undefined,
};
