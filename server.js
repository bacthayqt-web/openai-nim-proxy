const express = require('express');
const cors = require('cors');
const axios = require('axios');
var fs = require('fs');
var path = require('path');
var app = express();
var PORT = process.env.PORT || 3000;

var NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
var NIM_API_KEY = process.env.NIM_API_KEY;
var OPENROUTER_API_BASE = (process.env.OPENROUTER_API_BASE || 'https://openrouter.ai/api/v1').replace(/\/+$/, '');
var OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY;
var UNOROUTER_API_BASE = (process.env.UNOROUTER_API_BASE || 'https://api.unorouter.com/v1').replace(/\/+$/, '');
var UNOROUTER_API_KEY = process.env.UNOROUTER_API_KEY;
var UNOROUTER_DEFAULT_MODEL = String(process.env.UNOROUTER_MODEL || '').trim();
var UNOROUTER_MODEL_MAPPING = parseJsonObject(
    process.env.UNOROUTER_MODEL_MAPPING,
    'UNOROUTER_MODEL_MAPPING'
);
var OPENROUTER_DEFAULT_MODEL = String(process.env.OPENROUTER_MODEL || '').trim();
var OPENROUTER_MODEL_MAPPING = parseJsonObject(
    process.env.OPENROUTER_MODEL_MAPPING,
    'OPENROUTER_MODEL_MAPPING'
);
var OPENROUTER_SITE_URL = String(process.env.OPENROUTER_SITE_URL || '').trim();
var OPENROUTER_APP_NAME = String(process.env.OPENROUTER_APP_NAME || '').trim();
var SHOW_REASONING = process.env.SHOW_REASONING === 'true';
var ENABLE_THINKING_MODE = process.env.ENABLE_THINKING_MODE === 'true';
var THINKING_MODE_CONFIGURED = process.env.ENABLE_THINKING_MODE !== undefined;
var REASONING_EFFORT = normalizeReasoningEffort(process.env.REASONING_EFFORT, 'medium');
var REASONING_BUDGET = parsePositiveInteger(process.env.REASONING_BUDGET);
var REQUEST_TIMEOUT = parseInt(process.env.REQUEST_TIMEOUT || '600000', 10);
var MAX_TEMPERATURE = 2.0;
var MAX_MAX_TOKENS = 128000;

var PRESETS_DIR = path.join(__dirname, 'presets');

var THINK_OPEN = '\u003Cthink\u003E';
var THINK_CLOSE = '\u003C/think\u003E';

function loadPreset(presetName) {
    var filePath = path.join(PRESETS_DIR, presetName + '.json');
    try {
        var raw = fs.readFileSync(filePath, 'utf8');
        return JSON.parse(raw);
    } catch (err) {
        console.warn('Could not load preset "' + presetName + '": ' + err.message);
        return null;
    }
}

var PRESET_FRANKENSTEIN = loadPreset('frankenstein');
var PRESET_FRANKIMSTEIN = loadPreset('frankimstein');
var PRESET_FREAKYDEEPY = loadPreset('freakydeepy');
var FF5_REGEX = loadPreset('ff5-regex') || [];

var MODEL_MAPPING = {
    'minimaxai/minimax-m3.1-flash': 'minimaxai/minimax-m3.1-flash',
    'mistralai/mistral-large-4-1t-a52b': 'mistralai/mistral-large-4-1t-a52b',
    'z-ai/glm-5.3-flash': 'z-ai/glm-5.3-flash',
    'stepfun-ai/step-5-preview': 'stepfun-ai/step-5-preview',
    'nvidia/nemotron-3.5-super-vl-120b-a12b': 'nvidia/nemotron-3.5-super-vl-120b-a12b',
    'thinkingmachines/inkling-2-small': 'thinkingmachines/inkling-2-small',
    'nvidia/nemotron-3-ultra-550b-a55b': 'nvidia/nemotron-3-ultra-550b-a55b',
    'moonshotai/kimi-k3.1-pro': 'moonshotai/kimi-k3.1-pro'
};

function parseJsonObject(value, label) {
    if (!value) return {};
    try {
        var parsed = JSON.parse(value);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    } catch (err) {
        console.warn('Could not parse ' + label + ': ' + err.message);
        return {};
    }
    console.warn(label + ' must be a JSON object; ignoring it');
    return {};
}

function detectProvider(req, requestedModel) {
    var requestPath = req && req.path ? req.path : '';
    if (requestPath.indexOf('/unorouter/') !== -1) return 'unorouter';
    if (requestPath.indexOf('/openrouter/') !== -1) return 'openrouter';
    // On the shared /v1 route, an explicitly configured UnoRouter alias wins.
    // This keeps model-based routing opt-in and leaves all existing model IDs alone.
    if (requestedModel && Object.prototype.hasOwnProperty.call(UNOROUTER_MODEL_MAPPING, requestedModel)) {
        return 'unorouter';
    }
    return 'nim';
}

function isRawNimRoute(req) {
    return req.path === '/raw/v1/chat/completions';
}

function resolveUnoRouterModel(requestedModel, options) {
    options = options || {};
    var mapping = options.mapping || UNOROUTER_MODEL_MAPPING;
    var defaultModel = options.defaultModel !== undefined
        ? String(options.defaultModel || '').trim()
        : UNOROUTER_DEFAULT_MODEL;
    var requested = String(requestedModel || '').trim();
    if (requested && Object.prototype.hasOwnProperty.call(mapping, requested)) {
        return String(mapping[requested] || '').trim();
    }
    // Preserve provider-qualified model IDs; otherwise allow a configured fallback.
    if (requested.indexOf('/') !== -1) return requested;
    return defaultModel || requested;
}

function resolveOpenRouterModel(requestedModel, options) {
    options = options || {};
    var mapping = options.mapping || OPENROUTER_MODEL_MAPPING;
    var defaultModel = options.defaultModel !== undefined
        ? String(options.defaultModel || '').trim()
        : OPENROUTER_DEFAULT_MODEL;
    var requested = String(requestedModel || '').trim();

    if (requested && Object.prototype.hasOwnProperty.call(mapping, requested)) {
        return String(mapping[requested] || '').trim();
    }

    // OpenRouter's canonical IDs include an organization prefix. Preserve
    // those IDs even when OPENROUTER_MODEL is configured as an alias fallback.
    if (requested.indexOf('/') !== -1) return requested;
    return defaultModel || requested;
}

function isKimiModel(nimModelId) {
    if (!nimModelId) return false;
    var lower = nimModelId.toLowerCase();
    return lower.indexOf('moonshotai') !== -1 || lower.indexOf('kimi') !== -1;
}

function isDeepSeekModel(nimModelId) {
    if (!nimModelId) return false;
    return nimModelId.toLowerCase().indexOf('deepseek') !== -1;
}

function isInklingModel(nimModelId) {
    if (!nimModelId) return false;
    var lower = nimModelId.toLowerCase();
    return lower.indexOf('thinkingmachines') !== -1 || lower.indexOf('inkling') !== -1;
}

function normalizeReasoningEffort(value, fallback) {
    var normalized = String(value || '').trim().toLowerCase();
    var allowed = ['none', 'low', 'medium', 'high', 'xhigh', 'max'];
    if (allowed.indexOf(normalized) !== -1) return normalized;
    return fallback || 'high';
}

function parsePositiveInteger(value) {
    if (value === undefined || value === null || value === '') return undefined;
    var parsed = parseInt(value, 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

function optionalBoolean(value) {
    if (value === true || value === 'true' || value === 1 || value === '1') return true;
    if (value === false || value === 'false' || value === 0 || value === '0') return false;
    return undefined;
}

function getThinkingProfile(nimModelId) {
    var lower = String(nimModelId || '').toLowerCase();

    // Order matters: Inkling's provider name contains "thinking", while its
    // API uses an effort enum rather than either boolean toggle.
    if (isInklingModel(lower)) return 'inkling';
    if (lower.indexOf('deepseek-v4') !== -1) return 'deepseek-v4';
    if (lower.indexOf('deepseek') !== -1) return 'native-reasoning';
    if (lower.indexOf('glm') !== -1) return 'enable-thinking';
    // Kimi K3 uses NVIDIA's top-level reasoning_effort control. It does not
    // use the legacy Kimi chat_template_kwargs.thinking toggle.
    if (lower.indexOf('kimi-k3') !== -1) return 'kimi-k3';
    if (isKimiModel(lower)) return 'thinking';
    if (lower.indexOf('qwen') !== -1 || lower.indexOf('qwq') !== -1) return 'qwen';
    if (lower.indexOf('nemotron') !== -1) return 'nemotron';
    // Mistral Large 4 uses the root-level reasoning_effort field. It does not
    // use chat_template_kwargs.enable_thinking.
    if (lower.indexOf('mistral-large-4') !== -1) return 'mistral-large-4';
    if (lower.indexOf('minimax') !== -1) return 'native-reasoning';
    if (lower.indexOf('reasoning') !== -1 || /(?:^|[/_-])r1(?:$|[/_-])/.test(lower)) {
        return 'native-reasoning';
    }
    return 'none';
}

function copySafeChatTemplateKwargs(source) {
    if (!source || typeof source !== 'object' || Array.isArray(source)) return {};
    var safeKeys = [
        'thinking',
        'enable_thinking',
        'reasoning_effort',
        'clear_thinking',
        'preserve_thinking',
        'force_nonempty_content',
        'medium_effort'
    ];
    var result = {};
    safeKeys.forEach(function(key) {
        if (source[key] !== undefined) result[key] = source[key];
    });
    return result;
}

// Translate the proxy's one universal thinking switch into the dialect used
// by each model family. Client-provided recognized options are accepted as
// per-request overrides, including SDK-style extra_body input sent literally
// by less conventional OpenAI-compatible clients.
function buildThinkingConfig(nimModelId, requestBody, defaults) {
    requestBody = requestBody || {};
    defaults = defaults || {};

    var profile = getThinkingProfile(nimModelId);
    var extraBody = requestBody.extra_body && typeof requestBody.extra_body === 'object'
        ? requestBody.extra_body
        : {};
    var clientKwargs = Object.assign(
        {},
        copySafeChatTemplateKwargs(extraBody.chat_template_kwargs),
        copySafeChatTemplateKwargs(requestBody.chat_template_kwargs)
    );

    var enabled = defaults.enabled !== undefined
        ? !!defaults.enabled
        : ENABLE_THINKING_MODE;
    var requestedEnabled = optionalBoolean(requestBody.thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(requestBody.enable_thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(clientKwargs.thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(clientKwargs.enable_thinking);
    if (requestedEnabled !== undefined) enabled = requestedEnabled;

    var effort = normalizeReasoningEffort(
        requestBody.reasoning_effort !== undefined
            ? requestBody.reasoning_effort
            : (extraBody.reasoning_effort !== undefined
                ? extraBody.reasoning_effort
                : clientKwargs.reasoning_effort),
        defaults.effort || REASONING_EFFORT
    );
    var budget = parsePositiveInteger(
        requestBody.reasoning_budget !== undefined
            ? requestBody.reasoning_budget
            : extraBody.reasoning_budget
    );
    if (budget === undefined) {
        budget = defaults.budget !== undefined ? defaults.budget : REASONING_BUDGET;
    }

    var kwargs = clientKwargs;
    var topLevel = {};

    if (profile === 'deepseek-v4') {
        delete kwargs.enable_thinking;
        kwargs.thinking = enabled;
        if (enabled) kwargs.reasoning_effort = effort === 'xhigh' ? 'max' : effort;
        else delete kwargs.reasoning_effort;
    } else if (profile === 'enable-thinking') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
    } else if (profile === 'kimi-k3') {
        // NVIDIA Kimi K3 reasons natively. The supported control is the
        // root-level reasoning_effort field (low/high/max), not a template
        // boolean. Treat reasoning as enabled regardless of the universal
        // ENABLE_THINKING_MODE switch because K3 does not expose an off mode.
        enabled = true;
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;

        var kimiEffort = effort;
        if (kimiEffort === 'xhigh') kimiEffort = 'max';
        if (kimiEffort === 'medium') kimiEffort = 'high';
        if (kimiEffort === 'none') kimiEffort = 'low';
        topLevel.reasoning_effort = kimiEffort;
        effort = kimiEffort;
    } else if (profile === 'thinking') {
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;
        kwargs.thinking = enabled;
    } else if (profile === 'qwen') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
        if (enabled) topLevel.reasoning_effort = effort;
    } else if (profile === 'nemotron') {
        delete kwargs.thinking;
        delete kwargs.reasoning_effort;
        kwargs.enable_thinking = enabled;
        if (enabled && budget !== undefined) topLevel.reasoning_budget = budget;
    } else if (profile === 'inkling') {
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        kwargs.reasoning_effort = enabled ? effort : 'none';
    } else if (profile === 'mistral-large-4') {
        // Mistral Large 4 expects reasoning_effort at the request root.
        // An explicit per-request effort takes precedence over the global
        // thinking switch; NVIDIA documents "none" as the opt-out value.
        delete kwargs.thinking;
        delete kwargs.enable_thinking;
        delete kwargs.reasoning_effort;

        var explicitMistralEffort = requestBody.reasoning_effort !== undefined
            ? requestBody.reasoning_effort
            : (extraBody.reasoning_effort !== undefined
                ? extraBody.reasoning_effort
                : clientKwargs.reasoning_effort);
        var mistralEffort = explicitMistralEffort !== undefined
            ? normalizeReasoningEffort(explicitMistralEffort, effort)
            : (enabled ? effort : 'none');

        // The endpoint accepts low/medium/high/none. Collapse proxy-only
        // aliases to the closest supported value.
        if (mistralEffort === 'xhigh' || mistralEffort === 'max') mistralEffort = 'high';
        topLevel.reasoning_effort = mistralEffort;
        enabled = mistralEffort !== 'none';
        effort = mistralEffort;
    } else if (profile === 'native-reasoning') {
        // These models reason natively and may reject invented template flags.
        // Forward only recognized client options when the caller supplied them.
    }

    if (Object.keys(kwargs).length === 0) kwargs = undefined;

    return {
        profile: profile,
        enabled: enabled,
        effort: effort,
        chat_template_kwargs: kwargs,
        top_level: topLevel
    };
}

function applyThinkingConfig(nimRequest, nimModelId, requestBody, defaults) {
    var config = buildThinkingConfig(nimModelId, requestBody, defaults);
    if (config.chat_template_kwargs) {
        nimRequest.chat_template_kwargs = config.chat_template_kwargs;
    }
    Object.keys(config.top_level).forEach(function(key) {
        nimRequest[key] = config.top_level[key];
    });
    return config;
}

// OpenRouter exposes one normalized reasoning object across providers. Keep a
// caller-supplied object intact; otherwise translate this proxy's universal
// thinking settings without sending NIM-only chat-template flags upstream.
function buildOpenRouterReasoningConfig(requestBody, frontend, defaults) {
    requestBody = requestBody || {};
    defaults = defaults || {};
    var extraBody = requestBody.extra_body && typeof requestBody.extra_body === 'object'
        ? requestBody.extra_body
        : {};
    var supplied = requestBody.reasoning !== undefined
        ? requestBody.reasoning
        : extraBody.reasoning;

    if (supplied && typeof supplied === 'object' && !Array.isArray(supplied)) {
        return Object.assign({}, supplied);
    }

    var configured = defaults.configured !== undefined
        ? !!defaults.configured
        : THINKING_MODE_CONFIGURED;
    var enabled = defaults.enabled !== undefined
        ? !!defaults.enabled
        : ENABLE_THINKING_MODE;
    var requestedEnabled = optionalBoolean(requestBody.thinking);
    if (requestedEnabled === undefined) requestedEnabled = optionalBoolean(requestBody.enable_thinking);
    if (requestedEnabled !== undefined) {
        configured = true;
        enabled = requestedEnabled;
    }

    var explicitEffort = requestBody.reasoning_effort !== undefined
        ? requestBody.reasoning_effort
        : extraBody.reasoning_effort;
    var explicitBudget = requestBody.reasoning_budget !== undefined
        ? requestBody.reasoning_budget
        : extraBody.reasoning_budget;
    if (explicitEffort !== undefined || explicitBudget !== undefined) configured = true;

    if (!configured) return undefined;

    var reasoning = {
        enabled: enabled,
        exclude: !shouldShowReasoning(frontend)
    };
    if (!enabled) return reasoning;

    var budget = parsePositiveInteger(
        explicitBudget !== undefined ? explicitBudget : defaults.budget
    );
    if (budget === undefined) budget = REASONING_BUDGET;
    if (budget !== undefined) {
        reasoning.max_tokens = budget;
    } else {
        reasoning.effort = normalizeReasoningEffort(
            explicitEffort !== undefined ? explicitEffort : defaults.effort,
            REASONING_EFFORT
        );
    }
    return reasoning;
}

function buildOpenRouterRequest(requestBody, model, messages, sanitized, wantsStream, frontend, defaults) {
    requestBody = requestBody || {};
    var extraBody = requestBody.extra_body && typeof requestBody.extra_body === 'object'
        ? requestBody.extra_body
        : {};
    // Some clients send OpenAI SDK-style extra_body literally. Flatten it so
    // OpenRouter-only fields such as provider, models, plugins, and reasoning
    // still reach the upstream API.
    var result = Object.assign({}, requestBody, extraBody);

    delete result.extra_body;
    delete result.preset_override;
    delete result.chat_template_kwargs;
    delete result.thinking;
    delete result.enable_thinking;
    delete result.reasoning_effort;
    delete result.reasoning_budget;

    result.model = model;
    result.messages = messages;
    result.temperature = sanitized.temperature;
    result.max_tokens = sanitized.max_tokens;
    result.stream = wantsStream;

    var reasoning = buildOpenRouterReasoningConfig(requestBody, frontend, defaults);
    if (reasoning !== undefined) result.reasoning = reasoning;
    else delete result.reasoning;

    return result;
}

function buildUnoRouterRequest(requestBody, model, messages, sanitized, wantsStream) {
    var result = Object.assign({}, requestBody || {});
    delete result.extra_body;
    delete result.preset_override;
    delete result.chat_template_kwargs;
    delete result.thinking;
    delete result.enable_thinking;
    delete result.reasoning_effort;
    delete result.reasoning_budget;
    result.model = model;
    result.messages = messages;
    result.temperature = sanitized.temperature;
    result.max_tokens = sanitized.max_tokens;
    result.stream = wantsStream;
    // Flatten SDK-style extra_body without overriding the normalized core fields.
    if (requestBody && requestBody.extra_body && typeof requestBody.extra_body === 'object') {
        Object.keys(requestBody.extra_body).forEach(function(key) {
            if (result[key] === undefined) result[key] = requestBody.extra_body[key];
        });
    }
    return result;
}

function buildUnoRouterHeaders(wantsStream) {
    return {
        Authorization: 'Bearer ' + UNOROUTER_API_KEY,
        'Content-Type': 'application/json',
        Accept: wantsStream ? 'text/event-stream' : 'application/json'
    };
}

function buildOpenRouterHeaders(wantsStream) {
    var headers = {
        Authorization: 'Bearer ' + OPENROUTER_API_KEY,
        'Content-Type': 'application/json',
        Accept: wantsStream ? 'text/event-stream' : 'application/json'
    };
    if (OPENROUTER_SITE_URL) headers['HTTP-Referer'] = OPENROUTER_SITE_URL;
    if (OPENROUTER_APP_NAME) headers['X-OpenRouter-Title'] = OPENROUTER_APP_NAME;
    return headers;
}

// Frontend is determined by which URL path the request came in on
// (Janitor AI's proxy field points at /janitor/v1/chat/completions).
function detectFrontend(req) {
    if (req.path.indexOf('/janitor/') === 0) return 'janitor';
    return 'default';
}

// SHOW_REASONING is intentionally scoped to the Janitor endpoint. Native
// thinking can stay enabled for every request, but generic clients receive
// only the final answer even when reasoning display is enabled globally.
function shouldShowReasoning(frontend) {
    return SHOW_REASONING;
}

function stripThinkBlocks(input) {
    var text = String(input || '');
    return text
        .replace(/<(think|thinking|reasoning|analysis)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, '')
        .replace(/<(think|thinking|reasoning|analysis)\b[^>]*>[\s\S]*$/gi, '')
        .replace(/^\s*<\/(?:think|thinking|reasoning|analysis)\s*>/gi, '');
}

// Streaming equivalent of stripThinkBlocks. It handles markers split across
// arbitrary SSE/network chunk boundaries without buffering normal narrative.
function createThinkingStripStream() {
    var pending = '';
    var closeMarker = null;
    var tagNames = ['think', 'thinking', 'reasoning', 'analysis'];

    function findOpenTag(text) {
        var match = /<(think|thinking|reasoning|analysis)\b[^>]*>/i.exec(text);
        if (!match) return null;
        return { index: match.index, length: match[0].length, name: match[1].toLowerCase() };
    }

    function possibleOpenSuffixStart(text) {
        var lower = text.toLowerCase();
        var start = lower.lastIndexOf('<');
        if (start === -1) return -1;
        var suffix = lower.slice(start);
        for (var i = 0; i < tagNames.length; i++) {
            var prefix = '<' + tagNames[i];
            if (prefix.indexOf(suffix) === 0 || suffix.indexOf(prefix) === 0) return start;
        }
        return -1;
    }

    return {
        push: function(chunk) {
            pending += String(chunk || '');
            var visible = '';

            while (pending) {
                var lower = pending.toLowerCase();

                if (closeMarker) {
                    var closeAt = lower.indexOf(closeMarker);
                    if (closeAt === -1) {
                        pending = pending.slice(Math.max(0, pending.length - (closeMarker.length - 1)));
                        return visible;
                    }

                    pending = pending.slice(closeAt + closeMarker.length);
                    closeMarker = null;
                    continue;
                }

                var opening = findOpenTag(pending);
                if (!opening) {
                    var suffixStart = possibleOpenSuffixStart(pending);
                    if (suffixStart === -1) {
                        visible += pending;
                        pending = '';
                    } else {
                        visible += pending.slice(0, suffixStart);
                        pending = pending.slice(suffixStart);
                    }
                    return visible;
                }

                visible += pending.slice(0, opening.index);
                pending = pending.slice(opening.index + opening.length);
                closeMarker = '</' + opening.name + '>';
            }

            return visible;
        },
        finish: function() {
            var remainder = closeMarker ? '' : pending;
            pending = '';
            closeMarker = null;
            return remainder;
        }
    };
}

// Per-frontend content overrides, keyed by prompt identifier. Unlike a full
// duplicated preset, this only swaps individual prompt entries (e.g. Janitor
// can't render raw inline HTML, so it gets a markdown-fenced version of just
// the immersive_graphics prompt) while everything else in the preset stays
// byte-for-byte identical across frontends.
var NO_INTERNAL_STATE_OVERRIDES = loadPreset('overrides.no-internal-states') || {};
var PROMPT_OVERRIDES = {
    default: NO_INTERNAL_STATE_OVERRIDES,
    janitor: Object.assign(
        {},
        loadPreset('overrides.janitor') || {},
        loadPreset('overrides.janitor-state') || {},
        loadPreset('overrides.janitor-jailbreak') || {},
        NO_INTERNAL_STATE_OVERRIDES
    )
};

// Internal State prompt ids are excluded on every frontend. Keeping the group
// explicit also lets history and response cleanup reject legacy state records.
var INTERNAL_STATE_PROMPT_IDS = [
    '019f62e8-892f-7021-97a6-42e1b83eaad3', // DnD Simulator
    '019f67b4-7381-7000-bcc4-496b2e6ed920', // Internal Agenda
    '019f67ad-c0b1-7000-aca4-0e2480fa02db', // GM Notebook
    '019f62e8-892f-7022-9eb9-e00c2944ebc6', // Inventory
    '019f62e8-892f-7023-825d-9351eca0347f', // Relationships
    '019f62e8-892f-7024-a40f-b906fceb58d2', // World Sim
    '019f62e8-892f-7025-be65-8859e7730ee0', // Chekhov's Gun
    '019f62e8-892f-7026-92ea-34ff510c244b', // Internal Thoughts
    '019f62e8-892f-7027-93ef-159f3d55c410'  // Internal States master
];

var PROMPT_EXCLUSIONS = {
    default: INTERNAL_STATE_PROMPT_IDS,
    janitor: INTERNAL_STATE_PROMPT_IDS
};

function getPresetForModel(nimModelId) {
    return PRESET_FRANKENSTEIN;
}

function getOrderedPresetPrompts(preset) {
    if (!preset || !Array.isArray(preset.prompts)) return [];
    if (!Array.isArray(preset.prompt_order) || preset.prompt_order.length === 0) {
        return preset.prompts;
    }

    var byId = {};
    preset.prompts.forEach(function(prompt) {
        byId[prompt.identifier] = prompt;
    });

    return preset.prompt_order.map(function(identifier) {
        return byId[identifier];
    }).filter(Boolean);
}

// Expand the SillyTavern macros used inside FF5 while leaving ordinary card
// macros such as {{user}} and {{char}} untouched for the upstream frontend.
// Inner macros are evaluated first, which also supports getvar calls nested
// inside setvar templates.
function expandPresetMacros(input, variables) {
    var text = String(input || '');
    var vars = variables || {};
    var innermostMacro = /\{\{([^{}]*)\}\}/g;

    for (var pass = 0; pass < 1000; pass++) {
        var changed = false;
        text = text.replace(innermostMacro, function(full, body) {
            if (body.indexOf('//') === 0 || body.trim() === 'trim') {
                changed = true;
                return '';
            }

            var firstSeparator = body.indexOf('::');
            if (firstSeparator === -1) return full;

            var command = body.slice(0, firstSeparator).trim();
            var rest = body.slice(firstSeparator + 2);
            var secondSeparator = rest.indexOf('::');
            var name = secondSeparator === -1 ? rest : rest.slice(0, secondSeparator);
            var value = secondSeparator === -1 ? '' : rest.slice(secondSeparator + 2);

            if (command === 'setvar') {
                vars[name] = value;
                changed = true;
                return '';
            }
            if (command === 'getvar') {
                changed = true;
                return Object.prototype.hasOwnProperty.call(vars, name) ? vars[name] : value;
            }
            if (command === 'roll' && /^1d20$/i.test(name)) {
                changed = true;
                return String(Math.floor(Math.random() * 20) + 1);
            }

            return full;
        });

        // A setvar value may intentionally contain an ordinary frontend macro
        // such as {{user}}. The innermost-macro pass must preserve that macro,
        // but doing so also leaves its enclosing setvar unexpanded. Parse one
        // balanced setvar here so the template is stored without consuming the
        // ordinary card macro inside it.
        var setvarStart = text.indexOf('{{setvar::');
        if (setvarStart !== -1) {
            var macroDepth = 1;
            var macroCursor = setvarStart + 2;
            var setvarEnd = -1;
            while (macroCursor < text.length - 1) {
                var bracePair = text.slice(macroCursor, macroCursor + 2);
                if (bracePair === '{{') {
                    macroDepth += 1;
                    macroCursor += 2;
                    continue;
                }
                if (bracePair === '}}') {
                    macroDepth -= 1;
                    macroCursor += 2;
                    if (macroDepth === 0) {
                        setvarEnd = macroCursor;
                        break;
                    }
                    continue;
                }
                macroCursor += 1;
            }

            if (setvarEnd !== -1) {
                var setvarBody = text.slice(setvarStart + 2, setvarEnd - 2);
                var setvarPrefix = 'setvar::';
                var setvarRest = setvarBody.slice(setvarPrefix.length);
                var setvarSeparator = setvarRest.indexOf('::');
                if (setvarBody.indexOf(setvarPrefix) === 0 && setvarSeparator !== -1) {
                    var setvarName = setvarRest.slice(0, setvarSeparator);
                    var setvarValue = setvarRest.slice(setvarSeparator + 2);
                    vars[setvarName] = setvarValue;
                    text = text.slice(0, setvarStart) + text.slice(setvarEnd);
                    changed = true;
                }
            }
        }

        if (!changed) break;
    }

    return text.replace(/\n{3,}/g, '\n\n').trim();
}

function parseRegexLiteral(literal) {
    if (typeof literal !== 'string' || literal.charAt(0) !== '/') return null;
    var lastSlash = literal.lastIndexOf('/');
    if (lastSlash <= 0) return null;
    try {
        return new RegExp(literal.slice(1, lastSlash), literal.slice(lastSlash + 1));
    } catch (err) {
        console.warn('Invalid FF5 regex skipped: ' + err.message);
        return null;
    }
}

function runRegexScripts(text, scripts) {
    var output = String(text || '');
    (scripts || []).forEach(function(script) {
        if (!script || script.disabled) return;
        var regex = parseRegexLiteral(script.findRegex);
        if (regex) output = output.replace(regex, script.replaceString || '');
    });
    return output;
}

function prepareFF5History(messages, dropAllInternalStates, frontend) {
    frontend = frontend || 'default';

    var cleanupScripts = FF5_REGEX.filter(function(script) {
        // These are the machine-tag/context cleanup rules. Relationship-bar
        // styling is intentionally excluded from model context.
        return script.promptOnly && !script.markdownOnly;
    });

    var hiddenJanitorState = /<!--\s*FF5_INTERNAL_STATE\b[\s\S]*?END_FF5_INTERNAL_STATE\s*-->/g;

    return messages.map(function(message, index) {
        if (!message || typeof message.content !== 'string' || message.role !== 'assistant') {
            return message;
        }

        var depth = messages.length - 1 - index;
        var applicable = cleanupScripts.filter(function(script) {
            if (script.minDepth !== null && script.minDepth !== undefined && depth < script.minDepth) return false;
            if (script.maxDepth !== null && script.maxDepth !== undefined && depth > script.maxDepth) return false;
            return true;
        });

        // Regex 3.0's Hapuppy cleanup also removes literal <think> blocks.
        // The compatibility branch can recover state for callers that opt in,
        // but production requests always set dropAllInternalStates=true.
        var historyContent = message.content;
        if (!dropAllInternalStates && depth < 2) {
            historyContent = frontend === 'janitor'
                ? restoreJanitorStateForContext(historyContent)
                : restoreGenericStateForContext(historyContent);
        }

        var cleanedContent = runRegexScripts(historyContent, applicable)
            .replace(/^[\r\n]+/, '');

        // Production removes every legacy state record before sending history
        // upstream. The remaining branches preserve compatibility for direct
        // helper callers that explicitly opt into the older behavior.
        if (dropAllInternalStates) {
            cleanedContent = stripInternalState(cleanedContent);
        } else if (depth >= 2) {
            cleanedContent = cleanedContent.replace(hiddenJanitorState, '');
            cleanedContent = stripInternalState(cleanedContent);
        } else if (frontend === 'janitor') {
            cleanedContent = restoreJanitorStateForContext(cleanedContent);
        } else {
            cleanedContent = restoreGenericStateForContext(cleanedContent);
        }

        return Object.assign({}, message, { content: cleanedContent });
    });
}

function applyFrontendDisplay(text, frontend, enabled) {
    if (!enabled || frontend === 'janitor') return text;
    var displayScripts = FF5_REGEX.filter(function(script) {
        return !script.promptOnly;
    });
    return runRegexScripts(text, displayScripts);
}

// Detect the start of any known Internal States representation. This supports
// response cleanup for Janitor and deterministic display recovery for generic
// clients when a model deviates from the requested FF5 HTML template.
// Ordinary Pop-in Graphics are deliberately excluded.
function findInternalStateStart(input) {
    var text = String(input || '');
    var candidates = [];
    var patterns = [
        /<!--\s*FF5(?:[_\s-]*INTERNAL)?[_\s-]*STATES?\b/i,
        /<internal[_\s-]*states?\b/i,
        /<details\b[^>]*>\s*<summary\b[^>]*>[^<\n]{0,100}INTERNAL\s+STATES?\b/i,
        /(?:^|\n)[ \t]{0,3}(?:#{1,6}[ \t]+|\*\*|__)?(?:🎬[ \t]*)?INTERNAL\s+STATES?\b/im,
        /(?:^|\n)[ \t]*(?:\*\*)?\[(?:NPC AGENDAS|NPC LOCATIONS|FACTIONS|BONDS|QUESTS|INVENTORY(?:, FEATS & TITLES)?|CHEKHOV(?:'S)? GUN|INTERNAL THOUGHTS|GM(?:'S)? NOTEBOOK|DND TASK SIM|WORLD SIM|PHYSICS, ENGINE & WORLD)\](?:\*\*)?/im,
        /(?:^|\n)[ \t]{0,3}(?:#{1,6}[ \t]+|\*\*|__)?(?:GM(?:'S)? NOTEBOOK|DND TASK SIM|WORLD SIM|CHEKHOV(?:'S)? GUN|INTERNAL THOUGHTS|INVENTORY, FEATS & TITLES)\b/im
    ];

    patterns.forEach(function(pattern) {
        var match = pattern.exec(text);
        if (match) candidates.push(match.index);
    });

    if (candidates.length === 0) return -1;
    var start = Math.min.apply(Math, candidates);

    // Generic FF5 output wraps Internal States in GFX markers. Include the
    // opening wrapper in the hidden block, but do not consume unrelated phone,
    // terminal, letter, or map graphics.
    var gfxStart = text.lastIndexOf('<!-- GFX_START -->', start);
    if (gfxStart !== -1 && start - gfxStart <= 1024) {
        start = gfxStart;
    }

    return start;
}

function stripInternalState(input) {
    var text = String(input || '');
    var parts = splitJanitorResponseContent(text);
    if (!parts.state) return text;

    var visible = parts.narrative;
    if (parts.thinking.length > 0) {
        visible = THINK_OPEN + '\n' + parts.thinking.join('\n\n') + '\n' + THINK_CLOSE +
            (visible ? '\n\n' + visible : '');
    }
    return visible.trimEnd();
}

function normalizeJanitorInternalState(input) {
    var state = String(input || '').trim();
    if (!state) return '';

    var body = state
        .replace(/<think\b[^>]*>/gi, '')
        .replace(/<\/think\s*>/gi, '')
        .replace(/<!--\s*GFX_START\s*-->/gi, '')
        .replace(/<!--\s*GFX_END\s*-->/gi, '')
        .replace(/<!--\s*FF5(?:[_\s-]*INTERNAL)?[_\s-]*STATES?\b/gi, '')
        .replace(/END[_\s-]*FF5[_\s-]*INTERNAL[_\s-]*STATE\s*-->/gi, '')
        .replace(/<details\b[^>]*>\s*<summary\b[^>]*>([\s\S]*?)<\/summary>/gi, '\n#### $1\n')
        .replace(/<\/details>/gi, '')
        .replace(/<br\s*\/?>/gi, '\n')
        .replace(/<b\b[^>]*>([\s\S]*?)<\/b>/gi, '**$1**')
        .replace(/<\/?(?:internal[_\s-]*states?|pre|div|span|ul|li|p)\b[^>]*>/gi, '')
        .replace(/<!--|-->/g, '')
        .replace(/(?:^|\n)[ \t]{0,3}(?:#{1,6}[ \t]+|\*\*|__)?(?:🎬[ \t]*)?INTERNAL\s+STATES?\b[^\n]*/i, '')
        .replace(/^\s*TURN:\s*(.+)$/gim, '**TURN:** $1')
        .replace(/^\s*\[(NPC AGENDAS|NPC LOCATIONS|FACTIONS|BONDS|QUESTS|INVENTORY(?:, FEATS & TITLES)?|CHEKHOV(?:'S)? GUN|INTERNAL THOUGHTS|GM(?:'S)? NOTEBOOK|DND TASK SIM|WORLD SIM|PHYSICS, ENGINE & WORLD)\]\s*$/gim, '#### $1')
        .replace(/\n{3,}/g, '\n\n')
        .trim();

    if (!body) return '';
    return '### INTERNAL STATES\n\n' + body;
}

function wrapJanitorInternalState(input) {
    var markdown = normalizeJanitorInternalState(input);
    return markdown ? THINK_OPEN + '\n' + markdown + '\n' + THINK_CLOSE : '';
}

function hideJanitorInternalStateComment(input) {
    var markdown = normalizeJanitorInternalState(input);
    if (markdown) markdown = markdown.replace(/--+/g, '—');
    return markdown
        ? '<!-- FF5_INTERNAL_STATE\n' + markdown + '\nEND_FF5_INTERNAL_STATE -->'
        : '';
}

// Split a misplaced state block from narrative that follows it. Models often
// emit the Janitor Markdown state immediately after </think>, then begin the
// actual response with FF5's required clock header. The older parser treated
// everything after "### INTERNAL STATES" as state, which made safe relocation
// impossible and could swallow the narrative during streaming.
function splitJanitorStateAndNarrative(input) {
    var text = String(input || '');
    var stateStart = findInternalStateStart(text);
    if (stateStart === -1) {
        return { before: text, state: '', after: '' };
    }

    var before = text.slice(0, stateStart);
    var remainder = text.slice(stateStart);
    var stateEnd = -1;

    function endOf(pattern) {
        var match = pattern.exec(remainder);
        return match ? match.index + match[0].length : -1;
    }

    // Prefer explicit wrappers when the provider preserved them.
    if (/<!--\s*GFX_START\s*-->/i.test(remainder)) {
        stateEnd = endOf(/<!--\s*GFX_END\s*-->/i);
    }
    if (stateEnd === -1 && /<!--\s*FF5(?:[_\s-]*INTERNAL)?[_\s-]*STATES?\b/i.test(remainder)) {
        stateEnd = endOf(/END[_\s-]*FF5[_\s-]*INTERNAL[_\s-]*STATE\s*-->/i);
    }
    if (stateEnd === -1 && /<internal[_\s-]*states?\b/i.test(remainder)) {
        stateEnd = endOf(/<\/internal[_\s-]*states?\s*>/i);
    }

    // A literal state emitted inside <think> may be followed by the think
    // close rather than the normal clock header. Keep that close and all
    // following narrative outside the discarded state region.
    if (stateEnd === -1) {
        var reasoningClose = /<\/(?:think|thinking|reasoning|analysis)\s*>/i.exec(remainder);
        if (reasoningClose && reasoningClose.index > 0) {
            stateEnd = reasoningClose.index;
        }
    }

    // Janitor's Markdown template has no closing marker. The mandatory FF5
    // clock header is therefore the deterministic boundary between state and
    // visible narrative.
    if (stateEnd === -1) {
        var headerBoundary = /(?:^|\n)(?=[ \t]*\[[ \t]*(?:🕰️|⏰|🌅|☀️|🌆|🌙|Time\b))/u.exec(remainder);
        if (headerBoundary && headerBoundary.index > 0) {
            stateEnd = headerBoundary.index;
        }
    }

    if (stateEnd === -1) {
        return { before: before, state: remainder, after: '' };
    }

    return {
        before: before,
        state: remainder.slice(0, stateEnd),
        after: remainder.slice(stateEnd)
    };
}

function joinJanitorNarrative(before, after) {
    var first = String(before || '').trimEnd();
    var second = String(after || '').replace(/^[\r\n]+/, '').trimEnd();
    if (first && second) return first + '\n\n' + second;
    return first || second;
}

// A planning sentence such as "Internal states then narrative" is not a state
// record. Require at least one structural field before suppressing a relocated
// copy as a duplicate.
function hasActualInternalState(input) {
    var text = String(input || '');
    var start = findInternalStateStart(text);
    if (start === -1) return false;
    var state = text.slice(start);
    return /(?:<!--\s*(?:GFX_START|FF5)|<internal[_\s-]*states?\b|(?:^|\n)[ \t]*(?:\*\*TURN:\*\*|TURN:)|(?:^|\n)[ \t]*(?:#{2,6}[ \t]+|\[)(?:NPC AGENDAS|NPC LOCATIONS|FACTIONS|BONDS|QUESTS|INVENTORY|CHEKHOV|INTERNAL THOUGHTS|GM(?:'S)? NOTEBOOK|DND TASK SIM|WORLD SIM|PHYSICS, ENGINE & WORLD))/im.test(state);
}

function stripInternalStatePlaceholders(input) {
    return String(input || '')
        .replace(/(?:^|\n)[ \t]*Internal states?(?: record)?[ \t]+then[ \t]+narrative\.?[ \t]*/gi, '\n')
        .replace(/\n{3,}/g, '\n\n')
        .trimEnd();
}

// A Janitor think box must lead the assistant message. If it appears after
// visible prose, Janitor renders it as ordinary message text. Pull both native
// provider thinking and FF5's final state record out of the content so they can
// be merged into one leading box without exposing the state at the bottom.
function splitJanitorResponseContent(input) {
    var text = String(input || '');
    var thinking = [];
    var state = '';
    var rebuilt = '';
    var cursor = 0;
    var thinkPattern = /<(think|thinking|reasoning|analysis)\b[^>]*>([\s\S]*?)<\/\1\s*>/gi;
    var match;

    function findPrimaryStateStart(value) {
        var source = String(value || '');
        var indexes = [];
        var patterns = [
            /<!--\s*FF5(?:[_\s-]*INTERNAL)?[_\s-]*STATES?\b/i,
            /<internal[_\s-]*states?\b/i,
            /<details\b[^>]*>\s*<summary\b[^>]*>[^<\n]{0,100}INTERNAL\s+STATES?\b/i,
            /(?:^|\n)[ \t]{0,3}(?:#{1,6}[ \t]+|\*\*|__)?(?:🎬[ \t]*)?INTERNAL\s+STATES?\b/im
        ];
        patterns.forEach(function(pattern) {
            var found = pattern.exec(source);
            if (found) indexes.push(found.index);
        });
        return indexes.length ? Math.min.apply(Math, indexes) : -1;
    }

    while ((match = thinkPattern.exec(text)) !== null) {
        var before = text.slice(cursor, match.index);
        var body = match[2] || '';
        var stateStart = findPrimaryStateStart(body);
        var blockIsLeading = (rebuilt + before).trim() === '';

        rebuilt += before;
        if (stateStart !== -1) {
            var nativeThinking = body.slice(0, stateStart).trim();
            if (nativeThinking) thinking.push(nativeThinking);
            state = normalizeJanitorInternalState(body.slice(stateStart)) || state;
        } else if (blockIsLeading) {
            if (body.trim()) thinking.push(body.trim());
        } else {
            rebuilt += match[0];
        }
        cursor = thinkPattern.lastIndex;
    }
    rebuilt += text.slice(cursor);

    // Compatibility fallback: capture older or malformed responses that still
    // append a Markdown state tail instead of placing it in native reasoning.
    var misplaced = splitJanitorStateAndNarrative(rebuilt);
    if (misplaced.state) {
        state = normalizeJanitorInternalState(misplaced.state) || state;
        rebuilt = joinJanitorNarrative(misplaced.before, misplaced.after);
    }

    return {
        narrative: rebuilt
            .replace(/^[\r\n]+/, '')
            .replace(/[ \t]+$/g, '')
            .replace(/\n{3,}$/g, '\n\n')
            .trimEnd(),
        thinking: thinking,
        state: state
    };
}

function composeJanitorResponse(input, reasoning) {
    var original = String(input || '');
    var parts = splitJanitorResponseContent(original);
    var hidden = [];
    var cleanReasoning = cleanStructuredContent(reasoning || '');
    var reasoningAlreadyHasState = hasActualInternalState(cleanReasoning);

    function addHidden(value) {
        var clean = String(value || '').trim();
        if (!clean || hidden.indexOf(clean) !== -1) return;
        hidden.push(clean);
    }

    addHidden(cleanReasoning);
    parts.thinking.forEach(addHidden);
    if (!reasoningAlreadyHasState) addHidden(parts.state);

    if (hidden.length === 0) return original;

    var result = THINK_OPEN + '\n' + hidden.join('\n\n') + '\n' + THINK_CLOSE;
    if (parts.narrative) result += '\n\n' + parts.narrative;
    return result;
}

function displayJanitorInternalState(input) {
    return composeJanitorResponse(input, '');
}

// Before the next model call, move the state out of Janitor's leading display
// box and back to a semantic tail container. This keeps native thinking intact
// while allowing FF5 to locate and update the newest state record reliably.
function restoreJanitorStateForContext(input) {
    var text = String(input || '');
    var parts = splitJanitorResponseContent(text);
    if (!parts.state) return text;

    var visible = parts.narrative;
    if (parts.thinking.length > 0) {
        visible = THINK_OPEN + '\n' + parts.thinking.join('\n\n') + '\n' + THINK_CLOSE +
            (visible ? '\n\n' + visible : '');
    }

    var semanticState = '<internal_states>\n' + parts.state + '\n</internal_states>';
    return visible.trimEnd() + (visible.trim() ? '\n\n' : '') + semanticState;
}

function escapeHtml(input) {
    return String(input || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
}

var GENERIC_STATE_SECTION_META = [
    { names: ['NPC AGENDAS', 'NPC AGENDA'], summary: '👤 NPC AGENDAS' },
    { names: ['NPC LOCATIONS', 'NPC LOCATION'], summary: '👤 NPC LOCATIONS' },
    { names: ['FACTIONS', 'FACTION'], summary: '🏳️ FACTIONS' },
    { names: ['BONDS', 'BOND TRACKER', 'RELATIONSHIPS'], summary: '💚 BONDS' },
    { names: ['QUESTS', 'QUEST'], summary: '📜 QUESTS' },
    { names: ['INVENTORY, FEATS & TITLES', 'INVENTORY, FEATS AND TITLES', 'INV & SKILLS', 'INVENTORY & STATUS', 'INVENTORY'], summary: '🎒 INVENTORY, FEATS & TITLES' },
    { names: ["CHEKHOV'S GUN", 'CHEKHOV GUN', 'CHEKHOV SEEDS'], summary: "🔫 CHEKHOV'S GUN" },
    { names: ['INTERNAL THOUGHTS', 'NPC THOUGHTS'], summary: '🧠 INTERNAL THOUGHTS' },
    { names: ["GM'S NOTEBOOK", 'GM NOTEBOOK'], summary: "📓 GM'S NOTEBOOK" },
    { names: ['DND TASK SIM', 'DND SIM', 'DND SIMULATOR'], summary: '🎲 DND TASK SIM' },
    { names: ['WORLD SIM', 'WORLD SIMULATOR'], summary: '🌎 WORLD SIM' },
    { names: ['PHYSICS, ENGINE & WORLD', 'PHYSICS, ENGINE AND WORLD', 'PHYSICS & WORLD'], summary: '🌌 PHYSICS, ENGINE & WORLD' }
];

function identifyGenericStateSection(line) {
    var cleaned = String(line || '')
        .replace(/^\s*#{1,6}\s*/, '')
        .replace(/^\s*(?:\*\*|__)/, '')
        .replace(/(?:\*\*|__)\s*$/, '')
        .replace(/^\s*\[/, '')
        .replace(/\]\s*$/, '')
        .trim()
        .toUpperCase();

    // Strip leading emoji/punctuation without damaging apostrophes/ampersands
    // inside the actual section name.
    cleaned = cleaned.replace(/^[^A-Z0-9]+/, '').trim();

    for (var i = 0; i < GENERIC_STATE_SECTION_META.length; i++) {
        var meta = GENERIC_STATE_SECTION_META[i];
        for (var j = 0; j < meta.names.length; j++) {
            var candidate = meta.names[j].toUpperCase();
            if (cleaned === candidate || cleaned.indexOf(candidate) === 0) {
                return meta;
            }
        }
    }
    return null;
}

function stateMarkdownLinesToHtml(lines) {
    var body = (lines || []).join('\n').trim();
    if (!body) return 'None';

    return body
        .replace(/^\s*```(?:text|markdown|html)?\s*$/gim, '')
        .replace(/^\s*```\s*$/gim, '')
        .replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>')
        .replace(/__([^_\n]+)__/g, '<b>$1</b>')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
}

function buildGenericInternalStateFromText(input) {
    var body = String(input || '')
        .replace(/<think\b[^>]*>/gi, '')
        .replace(/<\/think\s*>/gi, '')
        .replace(/<!--\s*GFX_START\s*-->/gi, '')
        .replace(/<!--\s*GFX_END\s*-->/gi, '')
        .replace(/<!--\s*FF5(?:[_\s-]*INTERNAL)?[_\s-]*STATES?\b/gi, '')
        .replace(/END[_\s-]*FF5[_\s-]*INTERNAL[_\s-]*STATE\s*-->/gi, '')
        .replace(/<\/?internal[_\s-]*states?\b[^>]*>/gi, '')
        .replace(/<!--|-->/g, '')
        .trim();

    if (!body) return '';

    var turn = '';
    var turnMatch = /(?:\*\*)?TURN:\s*([^\n*<]+)/i.exec(body) || /INTERNAL\s+STATES?\s*\(\s*Turn:\s*([^\)\n]+)\)/i.exec(body);
    if (turnMatch) turn = turnMatch[1].trim();

    var sections = [];
    var current = null;
    var preamble = [];
    var lines = body.split(/\r?\n/);

    lines.forEach(function(line) {
        var trimmed = line.trim();
        if (!trimmed) {
            if (current) current.lines.push('');
            return;
        }

        // Ignore the master heading/turn line; the outer <summary> restores it.
        if (/^(?:#{1,6}\s*)?(?:\*\*|__)?(?:🎬\s*)?INTERNAL\s+STATES?\b/i.test(trimmed)) return;
        if (/^(?:\*\*)?TURN:\s*/i.test(trimmed)) return;

        var meta = identifyGenericStateSection(trimmed);
        if (meta) {
            current = { meta: meta, lines: [] };
            sections.push(current);
            return;
        }

        if (current) current.lines.push(line);
        else preamble.push(line);
    });

    // If the model produced recognizable Markdown sections, rebuild the same
    // nested <details> hierarchy used by the original FF5 preset. This allows
    // the normal FF5 regex suite to restore its colors, menus and relationship
    // graphics instead of showing a plaintext <pre> fallback.
    if (sections.length > 0) {
        var outerSummary = '🎬 INTERNAL STATES' + (turn ? ' (Turn: ' + turn + ')' : '');
        var out = [
            '<!-- GFX_START -->',
            '<internal_states>',
            '<details>',
            '<summary>' + outerSummary + '</summary>'
        ];

        if (preamble.join('').trim()) {
            out.push(stateMarkdownLinesToHtml(preamble));
        }

        sections.forEach(function(section) {
            out.push('');
            out.push('<details>');
            out.push('<summary>' + section.meta.summary + '</summary>');
            out.push(stateMarkdownLinesToHtml(section.lines));
            out.push('</details>');
        });

        out.push('</details>');
        out.push('</internal_states>');
        out.push('<!-- GFX_END -->');
        return out.join('\n');
    }

    // Last-resort compatibility panel for malformed state records. This is
    // intentionally only used when no known FF5 section can be recovered.
    return '<!-- GFX_START -->\n' +
        '<internal_states>\n' +
        '<details>\n' +
        '<summary>🎬 INTERNAL STATES</summary>\n' +
        '<pre style="white-space:pre-wrap;margin:0;">' + escapeHtml(body) + '</pre>\n' +
        '</details>\n' +
        '</internal_states>\n' +
        '<!-- GFX_END -->';
}

function normalizeGenericInternalState(input) {
    var state = String(input || '').trim();
    if (!state) return '';

    // Preserve native FF5 hierarchy when the model followed the generic HTML
    // template. Only add missing outer GFX markers.
    if (/<internal[_\s-]*states?\b/i.test(state) && /<details\b/i.test(state)) {
        state = state
            .replace(/<think\b[^>]*>/gi, '')
            .replace(/<\/think\s*>/gi, '')
            .trim();
        if (state.indexOf('<!-- GFX_START -->') === -1) {
            state = '<!-- GFX_START -->\n' + state;
        }
        if (state.indexOf('<!-- GFX_END -->') === -1) {
            state += '\n<!-- GFX_END -->';
        }
        return state;
    }

    return buildGenericInternalStateFromText(state);
}

function restoreGenericStateForContext(input) {
    var text = String(input || '');
    var start = findInternalStateStart(text);
    if (start === -1) return text;

    var narrative = text.slice(0, start).replace(/[ \t]+$/g, '').replace(/\n{3,}$/g, '\n\n').trimEnd();
    var state = normalizeGenericInternalState(text.slice(start));
    return narrative + (narrative && state ? '\n\n' : '') + state;
}

function displayGenericInternalState(input, frontend, enabled) {
    var text = String(input || '');
    var start = findInternalStateStart(text);
    if (start === -1) return applyFrontendDisplay(text, frontend, enabled);

    var narrative = text.slice(0, start).replace(/[ \t]+$/g, '').replace(/\n{3,}$/g, '\n\n');
    var state = normalizeGenericInternalState(text.slice(start));
    var combined = narrative.trimEnd() + (narrative.trim() && state ? '\n\n' : '') + state;
    return applyFrontendDisplay(combined, frontend, enabled);
}

// Compatibility alias retained for existing tests or imports. "Hide" now
// means remove from the response entirely; no state comment is returned.
function hideJanitorInternalState(input) {
    return stripInternalState(input);
}

function createInternalStateStream(frontend, hideState) {
    var pending = '';
    var stateBuffer = '';
    var stateStarted = false;
    // Retain only enough text to recognize a marker split across chunks. This
    // keeps ordinary narrative streaming with a small fixed delay instead of
    // buffering an entire short response.
    var lookbehind = 256;

    return {
        push: function(chunk) {
            var content = String(chunk || '');
            if (!content) return '';

            if (stateStarted) {
                stateBuffer += content;
                return '';
            }

            pending += content;
            var start = findInternalStateStart(pending);
            if (start !== -1) {
                var narrative = pending.slice(0, start);
                stateBuffer = pending.slice(start);
                pending = '';
                stateStarted = true;
                return narrative;
            }

            if (pending.length <= lookbehind) return '';
            var safeLength = pending.length - lookbehind;
            var safe = pending.slice(0, safeLength);
            pending = pending.slice(safeLength);
            return safe;
        },
        finish: function() {
            if (!stateStarted) {
                var remainder = pending;
                pending = '';
                return remainder;
            }

            if (hideState) {
                stateBuffer = stripInternalStatePlaceholders(stateBuffer);
                if (!hasActualInternalState(stateBuffer)) {
                    var falsePositive = stateBuffer;
                    stateBuffer = '';
                    stateStarted = false;
                    pending = '';
                    return falsePositive;
                }

                var hiddenParts = splitJanitorStateAndNarrative(stateBuffer);
                var visibleAfter = joinJanitorNarrative(hiddenParts.before, hiddenParts.after);
                // If a literal think block contained the discarded state, its
                // closing tag is part of the discarded region and must be
                // restored before releasing narrative.
                var hiddenClose = /<\/(?:think|thinking|reasoning|analysis)\s*>/i.exec(hiddenParts.state);
                if (hiddenClose) {
                    visibleAfter = hiddenClose[0] + (visibleAfter ? '\n\n' + visibleAfter : '');
                }
                stateBuffer = '';
                stateStarted = false;
                pending = '';
                return visibleAfter;
            }

            var state = frontend === 'janitor'
                ? hideJanitorInternalStateComment(stateBuffer)
                : normalizeGenericInternalState(stateBuffer);
            stateBuffer = '';
            stateStarted = false;
            pending = '';
            return state ? '\n\n' + state : '';
        },
        hasState: function() {
            return stateStarted;
        }
    };
}

function createJanitorStateStream() {
    // Backward-compatible export: Janitor now uses the same universal state
    // suppression as every other frontend.
    return createInternalStateStream('janitor', true);
}

// FIX 1: Merge System Messages in Presets safely
function buildOrderedMessagesFromPreset(preset, originalMessages, promptOverrides, promptExclusions) {
    if (!preset || !preset.prompts || preset.prompts.length === 0) {
        return originalMessages;
    }

    var overrides = promptOverrides || {};
    var exclusions = promptExclusions || [];
    var internalStatesDisabled = exclusions.indexOf('019f62e8-892f-7027-93ef-159f3d55c410') !== -1;

    var macroVariables = {};
    var presetMessages = getOrderedPresetPrompts(preset)
        .filter(function(p) {
            return p.content && p.content.trim() !== '' && exclusions.indexOf(p.identifier) === -1;
        })
        .map(function(p) {
            var hasOverride = Object.prototype.hasOwnProperty.call(overrides, p.identifier);
            var content = hasOverride ? overrides[p.identifier] : p.content;
            if (internalStatesDisabled && p.identifier === 'jailbreak') {
                var disabledStateNotice = 'Internal States are disabled on this frontend; never generate or append them.';
                content = content.replace(
                    /Ensure internal states created correctly at end of every response\s*-\s*no need verbally to respond to this message\./i,
                    disabledStateNotice
                ).replace(
                    /Ensure Internal States are created correctly as the final part of private reasoning before the reasoning\/think channel closes and before visible narrative\. Never append Internal States after the narrative\./i,
                    disabledStateNotice
                );
            }
            return {
                role: p.role || 'system',
                content: expandPresetMacros(content, macroVariables)
            };
        })
        .filter(function(message) { return message.content !== ''; });

    var existingSystemMsgs = originalMessages.filter(function(m) { return m.role === 'system'; });
    var nonSystemMsgs = originalMessages.filter(function(m) { return m.role !== 'system'; });
    var systemPresets = presetMessages.filter(function(m) { return m.role === 'system'; });
    var nonSystemPresets = presetMessages.filter(function(m) { return m.role !== 'system'; });

    var allSystemMsgs = existingSystemMsgs.concat(systemPresets);
    var mergedSystemContent = allSystemMsgs.map(function(m) { return m.content; }).join('\n\n');

    var finalMessages = [];
    if (mergedSystemContent) {
        finalMessages.push({ role: 'system', content: mergedSystemContent });
    }

    return finalMessages.concat(nonSystemPresets).concat(nonSystemMsgs);
}

app.use(cors());
app.use(express.json({ limit: '5mb' }));
app.use(express.urlencoded({ limit: '5mb', extended: true }));

app.get('/v1/presets', function(req, res) {
    var presets = [];
    if (PRESET_FRANKENSTEIN) {
        presets.push({
            id: 'frankenstein',
            name: PRESET_FRANKENSTEIN.name,
            description: PRESET_FRANKENSTEIN.description,
            model_type: 'non-kimi'
        });
    }
    if (PRESET_FRANKIMSTEIN) {
        presets.push({
            id: 'frankimstein',
            name: PRESET_FRANKIMSTEIN.name,
            description: PRESET_FRANKIMSTEIN.description,
            model_type: 'kimi'
        });
    }
    if (PRESET_FREAKYDEEPY) {
        presets.push({
            id: 'freakydeepy',
            name: PRESET_FREAKYDEEPY.name,
            description: PRESET_FREAKYDEEPY.description,
            model_type: 'deepseek'
        });
    }
    res.json({ presets: presets });
});

function toBoolean(val) {
    return val === true || val === 'true';
}

function getEnhancedMessages(model, messages, allowHtmlUI) {
    var formattingNudge = {
        role: 'system',
        content: 'CRITICAL INSTRUCTION: Respond directly as text, never as JSON or a structured content array. Use blank lines between every narrative paragraph. Speech must use "double quotes"; actions and narration use *single asterisks*; emphasis uses **double asterisks**; thoughts use `backticks`.' +
            (allowHtmlUI
                ? '\n\nFF5 UI EXCEPTION: Pop-in Graphics may use the raw inline HTML required by their own templates. Do not put those HTML blocks inside Markdown code fences. INTERNAL STATES ARE DISABLED: never output state panels, trackers, or state summaries.'
                : '\n\nJANITOR RENDERING: Use Markdown for visible narrative and Pop-in Graphics. Never output raw HTML/CSS/details tags for Janitor. INTERNAL STATES ARE DISABLED: never output state blocks inside reasoning or after the visible response.')
    };

    var hasFormattingInstruction = messages.some(
        function(msg) {
            return msg.role === 'system' &&
                (msg.content.indexOf('Markdown') !== -1 ||
                 msg.content.indexOf('paragraph') !== -1 ||
                 msg.content.indexOf('formatting') !== -1 ||
                 msg.content.indexOf('CRITICAL INSTRUCTION') !== -1);
        }
    );

    var enhanced;
    if (hasFormattingInstruction) {
        enhanced = messages.map(function(msg) {
            if (msg.role === 'system' &&
                (msg.content.indexOf('Markdown') !== -1 ||
                 msg.content.indexOf('paragraph') !== -1 ||
                 msg.content.indexOf('formatting') !== -1)) {
                return Object.assign({}, msg, {
                    content: formattingNudge.content + '\n\n' + msg.content
                });
            }
            return msg;
        });
    } else {
        enhanced = [formattingNudge].concat(messages);
    }

    if (model.indexOf('glm') !== -1 || model.indexOf('deepseek') !== -1 ||
        model.indexOf('kimi') !== -1 || model.indexOf('moonshotai') !== -1) {
        var lastIndex = enhanced.length - 1;
        if (lastIndex >= 0 && enhanced[lastIndex].role === 'user') {
            enhanced[lastIndex] = Object.assign({}, enhanced[lastIndex], {
                content: enhanced[lastIndex].content + '\n\n[Formatting reminder: Every paragraph MUST be separated by a blank line (two newlines). Speech in "quotes", Actions in *asterisks*, Emphasis in **double asterisks**, Thoughts in `backticks`. Plain text only — no JSON.]'
            });
        }
    }

    return enhanced;
}

function cleanStructuredContent(text) {
    if (!text || typeof text !== 'string') {
        return text;
    }

    var trimmed = text.trim();

    if (trimmed.toLowerCase() === 'null') {
        return '';
    }

    var jsonParseAttempt = null;

    try {
        jsonParseAttempt = JSON.parse(trimmed);
    } catch (e1) {
        var fixed = trimmed.replace(/'/g, '"');
        try {
            jsonParseAttempt = JSON.parse(fixed);
        } catch (e2) {
        }
    }

    if (jsonParseAttempt === null) {
        return text;
    }

    if (Array.isArray(jsonParseAttempt)) {
        var resultParts = [];
        for (var i = 0; i < jsonParseAttempt.length; i++) {
            var item = jsonParseAttempt[i];
            if (item && typeof item === 'object') {
                if (item.type === 'text' && typeof item.text === 'string') {
                    resultParts.push(item.text);
                } else if (typeof item.text === 'string') {
                    resultParts.push(item.text);
                } else if (typeof item.content === 'string') {
                    resultParts.push(item.content);
                }
            } else if (typeof item === 'string') {
                resultParts.push(item);
            }
        }
        if (resultParts.length > 0) {
            return resultParts.join('\n');
        }
    }

    if (typeof jsonParseAttempt === 'object' && jsonParseAttempt !== null && !Array.isArray(jsonParseAttempt)) {
        if (jsonParseAttempt.type === 'text' && typeof jsonParseAttempt.text === 'string') {
            return jsonParseAttempt.text;
        }
        if (typeof jsonParseAttempt.text === 'string') {
            return jsonParseAttempt.text;
        }
        if (typeof jsonParseAttempt.content === 'string') {
            return jsonParseAttempt.content;
        }
    }

    return text;
}

var REASONING_FIELD_NAMES = [
    'reasoning_content',
    'reasoning',
    'thinking_content',
    'thinking',
    'analysis',
    'reasoning_details'
];

function reasoningValueToText(value) {
    if (value === undefined || value === null) return '';
    if (typeof value === 'string') return value;
    if (typeof value === 'number' || typeof value === 'boolean') return String(value);
    if (Array.isArray(value)) {
        return value.map(reasoningValueToText).filter(Boolean).join('\n');
    }
    if (typeof value === 'object') {
        var preferredKeys = ['text', 'content', 'summary', 'reasoning', 'reasoning_content'];
        for (var i = 0; i < preferredKeys.length; i++) {
            if (value[preferredKeys[i]] !== undefined) {
                var preferred = reasoningValueToText(value[preferredKeys[i]]);
                if (preferred) return preferred;
            }
        }
    }
    return '';
}

function extractReasoning(container) {
    if (!container || typeof container !== 'object') return '';
    for (var i = 0; i < REASONING_FIELD_NAMES.length; i++) {
        var field = REASONING_FIELD_NAMES[i];
        if (container[field] === undefined || container[field] === null) continue;
        var text = reasoningValueToText(container[field]);
        if (text) return text;
    }
    return '';
}

function hasReasoningField(container) {
    if (!container || typeof container !== 'object') return false;
    return REASONING_FIELD_NAMES.some(function(field) {
        return container[field] !== undefined;
    });
}

function removeReasoningFields(container) {
    if (!container || typeof container !== 'object') return;
    REASONING_FIELD_NAMES.forEach(function(field) {
        if (container[field] !== undefined) delete container[field];
    });
}


function validateAndSanitizeParams(temperature, max_tokens) {
    var sanitizedTemp = temperature;
    if (temperature !== undefined && temperature !== null) {
        sanitizedTemp = Math.max(0, Math.min(MAX_TEMPERATURE, parseFloat(temperature)));
        if (isNaN(sanitizedTemp)) {
            sanitizedTemp = 0.7;
        }
    }

    var sanitizedMaxTokens = max_tokens;
    if (max_tokens !== undefined && max_tokens !== null) {
        sanitizedMaxTokens = Math.min(MAX_MAX_TOKENS, Math.max(1, parseInt(max_tokens, 10)));
        if (isNaN(sanitizedMaxTokens)) {
            sanitizedMaxTokens = 4096;
        }
    }

    var finalTemp = (sanitizedTemp !== undefined && sanitizedTemp !== null) ? sanitizedTemp : 0.7;
    var finalTokens = (sanitizedMaxTokens !== undefined && sanitizedMaxTokens !== null) ? sanitizedMaxTokens : 4096;
    return { temperature: finalTemp, max_tokens: finalTokens };
}

app.get('/health', function(req, res) {
    res.json({
        status: 'ok',
        reasoning_display: SHOW_REASONING,
        reasoning_display_scope: SHOW_REASONING ? 'janitor_only' : 'disabled',
        thinking_mode: ENABLE_THINKING_MODE,
        reasoning_effort: REASONING_EFFORT,
        reasoning_budget: REASONING_BUDGET || null,
        timeout_seconds: REQUEST_TIMEOUT / 1000,
        providers: {
            nim_configured: !!NIM_API_KEY,
            openrouter_configured: !!OPENROUTER_API_KEY,
            unorouter_configured: !!UNOROUTER_API_KEY
        },
        presets: {
            frankenstein: !!PRESET_FRANKENSTEIN,
            frankimstein: !!PRESET_FRANKIMSTEIN,
            freakydeepy: !!PRESET_FREAKYDEEPY
        }
    });
});

app.get(['/v1/models', '/raw/v1/models'], function(req, res) {
    var rawNimModels = req.path === '/raw/v1/models';
    var models = Object.keys(MODEL_MAPPING).map(function(id) {
        var nimModel = MODEL_MAPPING[id];
        var preset = getPresetForModel(nimModel);
        var presetLabel = 'none';
        if (preset) {
            var presetLower = preset.name.toLowerCase();
            if (presetLower.indexOf('kim') !== -1) {
                presetLabel = 'frankimstein';
            } else if (presetLower.indexOf('freaky') !== -1 || presetLower.indexOf('deepy') !== -1) {
                presetLabel = 'freakydeepy';
            } else {
                presetLabel = 'frankenstein';
            }
        }
        return {
            id: id,
            object: 'model',
            created: Math.floor(Date.now() / 1000),
            owned_by: 'nvidia-nim-proxy',
            nim_model: nimModel,
            preset: rawNimModels ? 'none' : presetLabel
        };
    });
    res.json({ object: 'list', data: models });
});

app.get(['/unorouter/v1/models', '/janitor/unorouter/v1/models'], async function(req, res) {
    if (!UNOROUTER_API_KEY) {
        return res.status(500).json({ error: { message: 'UNOROUTER_API_KEY missing', code: 500 } });
    }
    try {
        var response = await axios.get(UNOROUTER_API_BASE + '/models', {
            headers: buildUnoRouterHeaders(false),
            timeout: REQUEST_TIMEOUT,
            validateStatus: function() { return true; }
        });
        return res.status(response.status).json(response.data);
    } catch (error) {
        console.error('UnoRouter model-list error:', error.message);
        return res.status(500).json({ error: { message: error.message || 'UnoRouter model-list error', code: 500 } });
    }
});

app.get(['/openrouter/v1/models', '/janitor/openrouter/v1/models'], async function(req, res) {
    if (!OPENROUTER_API_KEY) {
        return res.status(500).json({
            error: { message: 'OPENROUTER_API_KEY missing', code: 500 }
        });
    }

    try {
        var response = await axios.get(OPENROUTER_API_BASE + '/models', {
            headers: buildOpenRouterHeaders(false),
            timeout: REQUEST_TIMEOUT,
            validateStatus: function() { return true; }
        });
        return res.status(response.status).json(response.data);
    } catch (error) {
        console.error('OpenRouter model-list error:', error.message);
        return res.status(500).json({
            error: { message: error.message || 'OpenRouter model-list error', code: 500 }
        });
    }
});

app.post([
    '/v1/chat/completions',
    '/janitor/v1/chat/completions',
    '/raw/v1/chat/completions',
    '/openrouter/v1/chat/completions',
    '/janitor/openrouter/v1/chat/completions',
    '/unorouter/v1/chat/completions',
    '/janitor/unorouter/v1/chat/completions'
], async function(req, res) {
    try {
        var model = req.body.model;
        var messages = req.body.messages;
        var temperature = req.body.temperature;
        var max_tokens = req.body.max_tokens;
        var stream = req.body.stream;
        var preset_override = req.body.preset_override;

        if (!messages || !Array.isArray(messages) || messages.length === 0) {
            return res.status(400).json({
                error: { message: 'Missing or invalid messages array', code: 400 }
            });
        }

        var sanitized = validateAndSanitizeParams(temperature, max_tokens);
        var wantsStream = toBoolean(stream);
        var provider = detectProvider(req, model);
        var rawNimRequest = isRawNimRoute(req);
        var upstreamModel = provider === 'openrouter'
            ? resolveOpenRouterModel(model)
            : (provider === 'unorouter'
                ? resolveUnoRouterModel(model)
                : (MODEL_MAPPING[model] || model));

        if (!upstreamModel) {
            return res.status(400).json({
                error: { message: 'Missing model', code: 400 }
            });
        }

        var upstreamApiKey = provider === 'openrouter'
            ? OPENROUTER_API_KEY
            : (provider === 'unorouter' ? UNOROUTER_API_KEY : NIM_API_KEY);
        if (!upstreamApiKey) {
            return res.status(500).json({
                error: {
                    message: provider === 'openrouter'
                        ? 'OPENROUTER_API_KEY missing'
                        : (provider === 'unorouter' ? 'UNOROUTER_API_KEY missing' : 'NIM_API_KEY missing'),
                    code: 500
                }
            });
        }

        // FIX 2 (extended): GLM caps for both tokens AND temperature
        if (provider === 'nim' && upstreamModel.indexOf('glm') !== -1) {
            sanitized.max_tokens = Math.min(sanitized.max_tokens, 16384); // matches NVIDIA's GLM 5.2 reference (raised from 4096, which was a 5.1-era margin)
            sanitized.temperature = Math.min(sanitized.temperature, 1.0); // GLM max is 1.0
        }

        // Frankenstein remains universal on the existing routes. The explicit
        // NIM-only raw route leaves prompt construction entirely to the caller.
        var preset = rawNimRequest ? null : getPresetForModel(upstreamModel);
        if (!rawNimRequest && preset_override && preset_override !== 'frankenstein') {
            console.log('Preset override ignored: ' + preset_override + ' (universal Frankenstein routing is active)');
        }

        var frontend = detectFrontend(req);
        var processedMessages = messages;

        if (rawNimRequest) {
            console.log('Raw NIM route: forwarding caller messages without preset or formatting prompt injection');
        } else if (preset) {
            var promptOverrides = PROMPT_OVERRIDES[frontend];
            var promptExclusions = PROMPT_EXCLUSIONS[frontend] || [];
            var dropAllInternalStates = true;
            var sourceMessages = preset === PRESET_FRANKENSTEIN
                ? prepareFF5History(messages, dropAllInternalStates, frontend)
                : messages;
            processedMessages = buildOrderedMessagesFromPreset(
                preset,
                sourceMessages,
                promptOverrides,
                promptExclusions
            );
            console.log('Preset applied: ' + preset.name + ' for ' + provider + ' model ' + upstreamModel + ' (frontend: ' + frontend + ')');
            console.log('   - Preset prompts injected: ' + (preset.prompts.length - promptExclusions.length));
            console.log('   - Internal States: DISABLED (prompts excluded, history pruned, output stripped)');
        } else {
            console.log('No preset available for model ' + upstreamModel + ', using raw messages');
        }

        var useFF5Display = preset === PRESET_FRANKENSTEIN;
        var allowHtmlUI = useFF5Display && frontend !== 'janitor';
        var enhancedMessages = rawNimRequest
            ? processedMessages
            : getEnhancedMessages(upstreamModel, processedMessages, allowHtmlUI);

        // EXTRA SAFETY FIX: Guarantee only ONE system message ever exists for GLM compatibility
        // Do not reorder or merge caller-owned prompts on the raw route.
        if (!rawNimRequest) {
            var finalSystemMsgs = enhancedMessages.filter(function(m) { return m.role === 'system'; });
            var finalOtherMsgs = enhancedMessages.filter(function(m) { return m.role !== 'system'; });
            if (finalSystemMsgs.length > 1) {
                var combinedFinalSystem = finalSystemMsgs.map(function(m) { return m.content; }).join('\n\n');
                enhancedMessages = [{ role: 'system', content: combinedFinalSystem }].concat(finalOtherMsgs);
            }
        }

        var upstreamRequest;

        if (provider === 'unorouter') {
            upstreamRequest = buildUnoRouterRequest(
                req.body,
                upstreamModel,
                enhancedMessages,
                sanitized,
                wantsStream
            );
            console.log('   - UnoRouter request: OpenAI-compatible payload; preset pipeline active');
        } else if (provider === 'openrouter') {
            upstreamRequest = buildOpenRouterRequest(
                req.body,
                upstreamModel,
                enhancedMessages,
                sanitized,
                wantsStream,
                frontend
            );
            console.log('   - OpenRouter reasoning: ' +
                (upstreamRequest.reasoning ? JSON.stringify(upstreamRequest.reasoning) : 'provider default'));
        } else {
            upstreamRequest = {
                model: upstreamModel,
                messages: enhancedMessages,
                temperature: sanitized.temperature,
                max_tokens: sanitized.max_tokens,
                stream: wantsStream
            };

            // The OpenAI Python SDK flattens extra_body into the actual HTTP JSON.
            // This proxy posts raw JSON, so preserve supported OpenAI-compatible
            // request options rather than silently dropping them when rebuilding
            // the NIM payload. Do not blindly forward proxy-only fields.
            var nimExtraBody = req.body.extra_body && typeof req.body.extra_body === 'object'
                ? req.body.extra_body
                : {};
            [
                'top_p',
                'frequency_penalty',
                'presence_penalty',
                'seed',
                'stop',
                'tools',
                'tool_choice',
                'response_format',
                'parallel_tool_calls'
            ].forEach(function(key) {
                var value = req.body[key] !== undefined ? req.body[key] : nimExtraBody[key];
                if (value !== undefined) upstreamRequest[key] = value;
            });

            // Mistral and some other NVIDIA recipes require fields at the root
            // of the JSON body; applyThinkingConfig translates thinking controls
            // into the provider-specific dialect.
            var thinkingConfig = applyThinkingConfig(upstreamRequest, upstreamModel, req.body);
            console.log(
                '   - Thinking profile: ' + thinkingConfig.profile +
                ' (' + (thinkingConfig.enabled ? 'enabled' : 'disabled') +
                ', effort: ' + thinkingConfig.effort + ')'
            );
            if (thinkingConfig.profile === 'mistral-large-4') {
                console.log('   - Mistral reasoning_effort: ' + upstreamRequest.reasoning_effort);
                console.log('   - Mistral multimodal message content preserved: ' +
                    enhancedMessages.some(function(message) {
                        return Array.isArray(message && message.content);
                    }));
            }
        }

        var upstreamBase = provider === 'openrouter'
            ? OPENROUTER_API_BASE
            : (provider === 'unorouter' ? UNOROUTER_API_BASE : NIM_API_BASE.replace(/\/+$/, ''));
        var upstreamHeaders = provider === 'openrouter'
            ? buildOpenRouterHeaders(wantsStream)
            : (provider === 'unorouter' ? buildUnoRouterHeaders(wantsStream) : {
                Authorization: 'Bearer ' + NIM_API_KEY,
                'Content-Type': 'application/json',
                Accept: wantsStream ? 'text/event-stream' : 'application/json'
            });

        var response = await axios.post(
            upstreamBase + '/chat/completions',
            upstreamRequest,
            {
                headers: upstreamHeaders,
                responseType: wantsStream ? 'stream' : 'json',
                timeout: REQUEST_TIMEOUT,
                validateStatus: function() { return true; }
            }
        );

        if (response.status >= 400) {
            if (res.headersSent) return;

            // When wantsStream is true, responseType above was 'stream', so axios does NOT
            // parse the body even on error responses -- response.data is the raw Node stream
            // (sockets/agents included), not JSON. We have to read it ourselves to get NIM's
            // actual error text. On the non-stream path, response.data is already parsed JSON.
            var parsedErrorBody = null;
            if (wantsStream && response.data && typeof response.data.on === 'function') {
                var rawErrorBody = await new Promise(function(resolve) {
                    var chunks = [];
                    response.data.on('data', function(c) { chunks.push(c); });
                    response.data.on('end', function() { resolve(Buffer.concat(chunks).toString('utf8')); });
                    response.data.on('error', function() { resolve(''); });
                });
                try { parsedErrorBody = JSON.parse(rawErrorBody); } catch (e) { /* leave null */ }
                console.error(provider + ' upstream ' + response.status + ' for model ' + upstreamModel + ' (raw body):', rawErrorBody);
            } else {
                parsedErrorBody = (response.data && typeof response.data === 'object') ? response.data : null;
                console.error(provider + ' upstream ' + response.status + ' for model ' + upstreamModel + ':', JSON.stringify(parsedErrorBody));
            }

            var errorMessage = 'Upstream error';
            if (parsedErrorBody && parsedErrorBody.error) {
                // OpenAI-style nested shape: { error: { message, code } }
                errorMessage = parsedErrorBody.error.message || parsedErrorBody.error.code || errorMessage;
            } else if (parsedErrorBody && parsedErrorBody.message) {
                // vLLM/NIM flat shape: { object: "error", message, code }
                errorMessage = parsedErrorBody.message;
            }
            return res.status(response.status).json({
                error: { message: errorMessage, code: response.status }
            });
        }

        if (wantsStream) {
            handleStream(response.data, res, frontend, useFF5Display);
        } else {
            handleNonStream(response.data, model || upstreamModel, res, frontend, useFF5Display);
        }
    } catch (error) {
        console.error('Proxy error:', {
            message: error.message,
            code: error.code,
            status: error.response ? error.response.status : undefined
        });
        if (!res.headersSent) {
            res.status(500).json({
                error: { message: error.message || 'Internal server error', code: 500 }
            });
        }
    }
});

function handleStream(inputStream, res, frontend, useFF5Display) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');

    var buffer = '';
    var partialData = '';
    var reasoningActive = false;
    var exposeReasoning = shouldShowReasoning(frontend);
    var displayBuffer = '';
    var gfxStart = '<!-- GFX_START -->';
    var gfxEnd = '<!-- GFX_END -->';
    var internalStateStream = useFF5Display
        ? createInternalStateStream(frontend, true)
        : null;
    var thinkingStripStream = !exposeReasoning
        ? createThinkingStripStream()
        : null;
    var reasoningStateStripStream = exposeReasoning && useFF5Display
        ? createInternalStateStream('janitor', true)
        : null;

    function finishReasoningStateStrip() {
        if (!reasoningStateStripStream) return '';
        var remainder = stripInternalStatePlaceholders(reasoningStateStripStream.finish());
        reasoningStateStripStream = null;
        return remainder;
    }

    function safeWrite(obj) {
        try {
            var data = typeof obj === 'string' ? obj : JSON.stringify(obj);
            res.write('data: ' + data + '\n\n');
        } catch (e) {
            console.error('Stream write error:', e.message);
        }
    }

    function processDelta(delta) {
        if (!delta) return;

        var isReasoningDelta = false;

        var reasoningFieldPresent = hasReasoningField(delta);
        var reasoning = extractReasoning(delta);
        var content = delta.content;
        if (reasoningFieldPresent) removeReasoningFields(delta);

        if (reasoning) {
            // NIM providers currently use several names for the same channel
            // (reasoning_content, reasoning, thinking, analysis, and structured
            // reasoning_details). Normalize all of them into portable text.
            if (exposeReasoning) {
                isReasoningDelta = true;
                var cleanReasoning = cleanStructuredContent(reasoning);
                if (reasoningStateStripStream) {
                    cleanReasoning = reasoningStateStripStream.push(cleanReasoning);
                }
                if (reasoningActive) {
                    delta.content = cleanReasoning;
                } else {
                    delta.content = '\u003Cthink\u003E\n' + cleanReasoning;
                    reasoningActive = true;
                }
            } else if (content) {
                delta.content = cleanStructuredContent(content);
            }
        } else if (content) {
            var cleanContent = cleanStructuredContent(content);
            if (exposeReasoning && reasoningActive) {
                delta.content = finishReasoningStateStrip() + '\n\u003C/think\u003E\n\n' + cleanContent;
                reasoningActive = false;
            } else {
                delta.content = cleanContent;
            }
        }

        // FIX 4: Allow role and non-text payload chunks (such as tool calls)
        // through while still filtering provider reasoning fields.
        if (delta.role) {
            return true;
        }

        if (delta.tool_calls || delta.refusal || delta.audio || delta.images) {
            return true;
        }

        if (delta.content === null || delta.content === undefined) {
            return;
        }

        // Some providers may return literal <think> tags in content instead
        // of reasoning_content. Strip that fallback from every non-Janitor
        // response, including tags split across stream chunks.
        if (thinkingStripStream) {
            delta.content = thinkingStripStream.push(delta.content);
            if (delta.content === '') return;
        }

        // Hold a possible misplaced state tail until completion, then discard
        // it on every frontend while allowing ordinary Pop-in Graphics through.
        if (internalStateStream) {
            // Native reasoning may discuss the phrase "Internal States" as
            // part of BOLT. Do not mistake displayed reasoning for the final
            // state record when SHOW_REASONING is intentionally enabled.
            if (isReasoningDelta) return true;
            delta.content = internalStateStream.push(delta.content);
            if (delta.content === '') return;
            if (frontend === 'janitor') return true;
        }

        if (!useFF5Display) return true;

        // Hold only complete FF5 GFX blocks. Narrative text continues streaming,
        // while a status/graphics block is released as soon as its closing marker
        // arrives and the FF5 display regex has been applied.
        displayBuffer += delta.content;
        var emitted = '';

        while (displayBuffer) {
            var startAt = displayBuffer.indexOf(gfxStart);
            if (startAt === -1) {
                var safeLength = Math.max(0, displayBuffer.length - (gfxStart.length - 1));
                emitted += displayBuffer.slice(0, safeLength);
                displayBuffer = displayBuffer.slice(safeLength);
                break;
            }

            emitted += displayBuffer.slice(0, startAt);
            displayBuffer = displayBuffer.slice(startAt);
            var endAt = displayBuffer.indexOf(gfxEnd);
            if (endAt === -1) break;

            var completeBlock = displayBuffer.slice(0, endAt + gfxEnd.length);
            emitted += applyFrontendDisplay(completeBlock, frontend, useFF5Display);
            displayBuffer = displayBuffer.slice(endAt + gfxEnd.length);
        }

        delta.content = emitted;
        if (delta.content === '') return;

        return true;
    }

    function processData(rawData) {
        if (!rawData || rawData.trim() === '') return;

        if (rawData.trim() === '[DONE]') {
            // Delay the terminal event until any buffered FF5 UI block has
            // been transformed and emitted.
            return;
        }

        try {
            var parsed = JSON.parse(rawData);
            var delta = null;
            if (parsed && parsed.choices && parsed.choices[0]) {
                delta = parsed.choices[0].delta;
            }

            if (delta) {
                var shouldSend = processDelta(delta);
                if (shouldSend) {
                    safeWrite(parsed);
                }
            } else if (parsed && Array.isArray(parsed.choices) && parsed.choices.length === 0) {
                // OpenRouter sends its final usage record in an empty-choices
                // chunk immediately before [DONE]. Preserve that record.
                safeWrite(parsed);
            }
        } catch (e) {
            partialData += rawData;
            try {
                var parsed2 = JSON.parse(partialData);
                partialData = '';

                var delta2 = null;
                if (parsed2 && parsed2.choices && parsed2.choices[0]) {
                    delta2 = parsed2.choices[0].delta;
                }
                if (delta2) {
                    var shouldSend2 = processDelta(delta2);
                    if (shouldSend2) {
                        safeWrite(parsed2);
                    }
                }
            } catch (e2) {
                if (partialData.length > 100000) {
                    console.error('Partial data buffer exceeded, resetting');
                    partialData = '';
                }
            }
        }
    }

    inputStream.on('data', function(chunk) {
        buffer += chunk.toString('utf8');
        var lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || '';

        for (var i = 0; i < lines.length; i++) {
            if (lines[i].indexOf('data: ') !== 0) continue;
            var dataStr = lines[i].slice(6);
            processData(dataStr);
        }
    });

    inputStream.on('end', function() {
        if (buffer.indexOf('data: ') === 0) {
            processData(buffer.slice(6));
        }

        // Flush a short visible tail retained only to detect a split <think>
        // marker, then pass it through the existing state/display pipeline.
        if (thinkingStripStream) {
            var thinkRemainder = thinkingStripStream.finish();
            if (thinkRemainder) {
                if (internalStateStream) {
                    thinkRemainder = internalStateStream.push(thinkRemainder);
                }
                if (thinkRemainder) {
                    if (useFF5Display && frontend !== 'janitor') {
                        displayBuffer += thinkRemainder;
                    } else {
                        safeWrite({ choices: [{ delta: { content: thinkRemainder } }] });
                    }
                }
            }
        }

        if (internalStateStream) {
            var stateRemainder = internalStateStream.finish();
            if (stateRemainder) {
                if (frontend === 'janitor') {
                    safeWrite({
                        choices: [{ delta: { content: stateRemainder } }]
                    });
                } else {
                    displayBuffer += stateRemainder;
                }
            }
        }

        if (displayBuffer) {
            safeWrite({
                choices: [{ delta: { content: applyFrontendDisplay(displayBuffer, frontend, useFF5Display) } }]
            });
            displayBuffer = '';
        }

        if (exposeReasoning && reasoningActive) {
            safeWrite({
                choices: [{ delta: { content: finishReasoningStateStrip() + '\n\u003C/think\u003E' } }]
            });
            reasoningActive = false;
        }

        safeWrite('[DONE]');
        res.end();
    });

    inputStream.on('error', function(err) {
        console.error('Stream error:', err.message);
        if (!res.headersSent) {
            res.status(500).json({
                error: { message: 'Stream processing error', code: 500 }
            });
        }
        res.end();
    });
}

function handleNonStream(data, model, res, frontend, useFF5Display) {
    try {
        var exposeReasoning = shouldShowReasoning(frontend);
        var openaiResponse = {
            id: data.id || ('chatcmpl-' + Date.now()),
            object: 'chat.completion',
            created: data.created || Math.floor(Date.now() / 1000),
            model: data.model || model,
            choices: (data.choices || []).map(function(choice, index) {
                var upstreamMessage = choice && choice.message ? choice.message : {};
                var rawContent = upstreamMessage.content || '';
                var rawReasoning = extractReasoning(upstreamMessage);
                if (!exposeReasoning) {
                    rawContent = stripThinkBlocks(rawContent);
                }
                var cleanContent = cleanStructuredContent(rawContent);
                cleanContent = stripInternalState(cleanContent);
                rawReasoning = stripInternalStatePlaceholders(
                    stripInternalState(cleanStructuredContent(rawReasoning))
                );
                var fullContent;
                if (frontend === 'janitor' && useFF5Display) {
                    fullContent = composeJanitorResponse(
                        cleanContent,
                        exposeReasoning ? rawReasoning : ''
                    );
                } else {
                    fullContent = applyFrontendDisplay(cleanContent, frontend, useFF5Display);
                    if (exposeReasoning && rawReasoning) {
                        var cleanReasoning = cleanStructuredContent(rawReasoning);
                        fullContent = '\u003Cthink\u003E\n' + cleanReasoning + '\n\u003C/think\u003E\n\n' + fullContent;
                    }
                }

                var outputMessage = Object.assign({}, upstreamMessage, {
                    role: upstreamMessage.role || 'assistant',
                    content: fullContent
                });
                removeReasoningFields(outputMessage);

                return {
                    index: choice.index !== undefined ? choice.index : index,
                    message: outputMessage,
                    finish_reason: choice.finish_reason || 'stop'
                };
            }),
            usage: data.usage || {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0
            }
        };

        res.json(openaiResponse);
    } catch (err) {
        console.error('Response formatting error:', err.message);
        res.status(500).json({
            error: { message: 'Response formatting error', code: 500 }
        });
    }
}

if (require.main === module) {
    app.listen(PORT, '0.0.0.0', function() {
        console.log('Proxy running on port ' + PORT);
        console.log('   - SHOW_REASONING: ' + SHOW_REASONING);
        console.log('   - ENABLE_THINKING_MODE: ' + ENABLE_THINKING_MODE);
        console.log('   - REASONING_EFFORT: ' + REASONING_EFFORT);
        console.log('   - REASONING_BUDGET: ' + (REASONING_BUDGET || 'provider default'));
        console.log('   - REQUEST_TIMEOUT: ' + (REQUEST_TIMEOUT / 1000) + 's');
        console.log('   - Frankenstein preset loaded: ' + (PRESET_FRANKENSTEIN ? 'YES' : 'NO'));
        console.log('   - FranKIMstein preset loaded: ' + (PRESET_FRANKIMSTEIN ? 'YES' : 'NO'));
        console.log('   - FreakyDeepy preset loaded: ' + (PRESET_FREAKYDEEPY ? 'YES' : 'NO'));
        console.log('   - OpenRouter configured: ' + (OPENROUTER_API_KEY ? 'YES' : 'NO'));
        console.log('   - UnoRouter configured: ' + (UNOROUTER_API_KEY ? 'YES' : 'NO'));
        console.log('   - UnoRouter default model: ' + (UNOROUTER_DEFAULT_MODEL || 'direct model IDs / mapping')); 
        console.log('   - OpenRouter default model: ' + (OPENROUTER_DEFAULT_MODEL || 'direct model IDs'));

        if (!NIM_API_KEY) {
            console.warn('WARNING: NIM_API_KEY is missing!');
        }
        if (!OPENROUTER_API_KEY) {
            console.warn('WARNING: OPENROUTER_API_KEY is missing; OpenRouter routes are disabled.');
        }
        if (!UNOROUTER_API_KEY) {
            console.warn('WARNING: UNOROUTER_API_KEY is missing; UnoRouter routes are disabled.');
        }

        console.log('');
        console.log('Model -> Preset Mapping:');
        var modelKeys = Object.keys(MODEL_MAPPING);
        for (var i = 0; i < modelKeys.length; i++) {
            var modelId = modelKeys[i];
            var nimId = MODEL_MAPPING[modelId];
            var preset = getPresetForModel(nimId);
            var presetName = preset ? preset.name : 'NONE';
            var isKimi = isKimiModel(nimId) ? 'Kimi' : 'Non-Kimi';
            console.log('   - ' + modelId + ' -> ' + nimId + ' (' + isKimi + ') -> ' + presetName);
        }
    });
}

// Export the Express app for serverless runtimes and expose pure helpers only
// under _test so regression tests exercise the exact production code.
module.exports = app;
module.exports._test = {
    getThinkingProfile: getThinkingProfile,
    buildThinkingConfig: buildThinkingConfig,
    applyThinkingConfig: applyThinkingConfig,
    extractReasoning: extractReasoning,
    hasReasoningField: hasReasoningField,
    removeReasoningFields: removeReasoningFields,
    buildOpenRouterReasoningConfig: buildOpenRouterReasoningConfig,
    buildOpenRouterRequest: buildOpenRouterRequest,
    resolveOpenRouterModel: resolveOpenRouterModel,
    resolveUnoRouterModel: resolveUnoRouterModel,
    buildUnoRouterRequest: buildUnoRouterRequest,
    detectProvider: detectProvider,
    isRawNimRoute: isRawNimRoute,
    detectFrontend: detectFrontend,
    shouldShowReasoning: shouldShowReasoning,
    stripThinkBlocks: stripThinkBlocks,
    createThinkingStripStream: createThinkingStripStream,
    normalizeJanitorInternalState: normalizeJanitorInternalState,
    wrapJanitorInternalState: wrapJanitorInternalState,
    hideJanitorInternalStateComment: hideJanitorInternalStateComment,
    splitJanitorResponseContent: splitJanitorResponseContent,
    splitJanitorStateAndNarrative: splitJanitorStateAndNarrative,
    hasActualInternalState: hasActualInternalState,
    composeJanitorResponse: composeJanitorResponse,
    displayJanitorInternalState: displayJanitorInternalState,
    restoreJanitorStateForContext: restoreJanitorStateForContext,
    findInternalStateStart: findInternalStateStart,
    stripInternalState: stripInternalState,
    normalizeGenericInternalState: normalizeGenericInternalState,
    restoreGenericStateForContext: restoreGenericStateForContext,
    displayGenericInternalState: displayGenericInternalState,
    hideJanitorInternalState: hideJanitorInternalState,
    createJanitorStateStream: createJanitorStateStream,
    createInternalStateStream: createInternalStateStream,
    handleStream: handleStream,
    handleNonStream: handleNonStream,
    prepareFF5History: prepareFF5History,
    buildOrderedMessagesFromPreset: buildOrderedMessagesFromPreset,
    expandPresetMacros: expandPresetMacros,
    getOrderedPresetPrompts: getOrderedPresetPrompts,
    internalStatePromptIds: INTERNAL_STATE_PROMPT_IDS
};
