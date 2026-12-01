/**
 * Post-tool finalization policy (experimental, opt-in).
 *
 * After every tool call in the latest assistant tool-call batch is a `read`
 * and every corresponding tool result is present and successful, rewrite the
 * next provider payload so that:
 *
 *   - the assistant message's natural-language `content` is cleared
 *     (`null`) while its `tool_calls` are preserved — this removes any
 *     premature answer the model emitted alongside the tool calls;
 *   - `tool_choice` is set to `none`.
 *
 * Rationale: small local models sometimes emit a preliminary (often wrong)
 * answer together with their tool calls and then repeat it after the tool
 * results arrive, instead of reconstructing the answer from the results.
 *
 * Usage: pi -e examples/extensions/finalize-after-read.ts ...
 *
 * Load this extension BEFORE any payload-logging extension (e.g.
 * debug-provider.ts) so the logger observes the transformed payload.
 *
 * Benchmark/experiment use only: forcing `tool_choice=none` after a
 * successful read batch prevents legitimate dependent follow-up reads in
 * multi-step tasks. Do not load it for general interactive workflows.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const READ_TOOL_NAME = "read";

type JsonObject = Record<string, unknown>;

/**
 * Markers that indicate a tool result is not a complete, successful read.
 * Covers explicit tool failures and Pi's native truncation/continuation
 * notices. Note: tool-argument parse/validation errors reach the provider
 * payload as plain text without an `is_error` flag, so they are matched
 * by text as well.
 */
const READ_FAILURE_PATTERNS: readonly RegExp[] = [
	/read failed:/i,
	/invalid arguments for tool/i,
	/validation failed for tool/i,
	/\[truncated\]/i,
	/\[showing lines\b.*\bto continue\]/i,
	/use offset\s*=\s*\d+/i,
	/more lines in file/i,
];

function isJsonObject(value: unknown): value is JsonObject {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toolCallName(toolCall: unknown): string | undefined {
	if (!isJsonObject(toolCall) || !isJsonObject(toolCall.function)) return undefined;
	return typeof toolCall.function.name === "string" ? toolCall.function.name : undefined;
}

function toolCallId(toolCall: unknown): string | undefined {
	if (!isJsonObject(toolCall)) return undefined;
	return typeof toolCall.id === "string" && toolCall.id.length > 0 ? toolCall.id : undefined;
}

/** Extracts the text of a provider tool result (string or text-block array). */
function resultText(content: unknown): string | undefined {
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		const chunks: string[] = [];
		for (const item of content) {
			if (isJsonObject(item) && item.type === "text" && typeof item.text === "string") {
				chunks.push(item.text);
			}
		}
		return chunks.length > 0 ? chunks.join("\n") : undefined;
	}
	return undefined;
}

/** True when a tool result message represents a complete, successful read. */
function isSuccessfulReadResult(message: unknown): boolean {
	if (!isJsonObject(message)) return false;
	if (message.role !== "tool") return false;
	if (message.is_error === true || message.isError === true) return false;
	const text = resultText(message.content);
	if (text === undefined || text.trim().length === 0) return false;
	for (const pattern of READ_FAILURE_PATTERNS) {
		if (pattern.test(text)) return false;
	}
	return true;
}

interface SuccessfulReadBatch {
	assistantIndex: number;
	toolCallIds: string[];
}

/**
 * Detects the latest completed assistant tool-call batch and verifies that
 * every call is a `read` and every corresponding tool result exists,
 * correlates by `tool_call_id` (tool results carry no `name`), and is
 * successful and complete. Tool call IDs are only unique within one batch,
 * so only the trailing messages are inspected.
 */
function detectSuccessfulReadBatch(payload: unknown): SuccessfulReadBatch | null {
	if (!isJsonObject(payload) || !Array.isArray(payload.messages)) return null;

	const messages = payload.messages as unknown[];
	let assistantIndex = -1;
	for (let index = messages.length - 1; index >= 0; index -= 1) {
		const message = messages[index];
		if (
			isJsonObject(message) &&
			message.role === "assistant" &&
			Array.isArray(message.tool_calls) &&
			message.tool_calls.length > 0
		) {
			assistantIndex = index;
			break;
		}
	}
	if (assistantIndex < 0) return null;

	const assistantMessage = messages[assistantIndex] as JsonObject;
	const calls = assistantMessage.tool_calls as unknown[];

	const callIds: string[] = [];
	for (const call of calls) {
		if (toolCallName(call) !== READ_TOOL_NAME) return null;
		const id = toolCallId(call);
		if (id === undefined) return null;
		callIds.push(id);
	}
	if (new Set(callIds).size !== callIds.length) return null;

	// Everything after the assistant message must be exactly the batch's
	// tool results: one per call, IDs matching, no extras, no other roles.
	const trailing = messages.slice(assistantIndex + 1);
	if (trailing.length !== calls.length) return null;

	const seen = new Set<string>();
	for (const result of trailing) {
		if (!isJsonObject(result) || result.role !== "tool") return null;
		const id = result.tool_call_id;
		if (typeof id !== "string" || !callIds.includes(id) || seen.has(id)) return null;
		if (!isSuccessfulReadResult(result)) return null;
		seen.add(id);
	}

	return { assistantIndex, toolCallIds: callIds };
}

/**
 * Returns a new payload with the premature assistant content cleared and
 * `tool_choice: "none"`, or `null` when the policy must not activate.
 * The input payload is never mutated; applying the result again produces a
 * deep-equal payload (idempotent).
 */
export function transformProviderPayload(payload: unknown): JsonObject | null {
	const batch = detectSuccessfulReadBatch(payload);
	if (batch === null || !isJsonObject(payload)) return null;

	const messages = payload.messages as unknown[];
	const assistantMessage = messages[batch.assistantIndex] as JsonObject;
	const newMessages = messages.slice();
	newMessages[batch.assistantIndex] = { ...assistantMessage, content: null };

	return { ...payload, messages: newMessages, tool_choice: "none" };
}

export default function (pi: ExtensionAPI): void {
	pi.on("before_provider_request", (event) => {
		const payload = event.payload;
		const batch = detectSuccessfulReadBatch(payload);
		if (batch === null) return undefined;

		const messages = (payload as JsonObject).messages as unknown[];
		const assistant = messages[batch.assistantIndex] as JsonObject;
		const alreadyCleared = assistant.content === null;
		const alreadyNone = payload.tool_choice === "none";
		if (alreadyCleared && alreadyNone) return undefined; // idempotent

		console.error(
			`[finalize-after-read] successful read batch (${batch.toolCallIds.join(", ")}); ` +
				"clearing premature assistant content and setting tool_choice=none",
		);
		return transformProviderPayload(payload);
	});
}
