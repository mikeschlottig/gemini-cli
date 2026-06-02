/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type {
  CountTokensResponse,
  GenerateContentResponse,
  GenerateContentParameters,
  CountTokensParameters,
  EmbedContentResponse,
  EmbedContentParameters,
  Content,
  Part,
} from '@google/genai';
import type { ContentGenerator } from '../core/contentGenerator.js';
import { UserTierId } from './types.js';

// OpenAI-compatible API types
interface OpenAIMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | Array<{ type: 'text'; text: string }> | null;
  name?: string;
  tool_calls?: Array<{
    id: string;
    type: 'function';
    function: {
      name: string;
      arguments: string;
    };
  }>;
  tool_call_id?: string;
}

interface OpenAIChoice {
  index: number;
  message: OpenAIMessage;
  finish_reason: string | null;
}

interface OpenAIUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

interface OpenAIChatCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: OpenAIChoice[];
  usage?: OpenAIUsage;
}

interface OpenAIChatCompletionRequest {
  model: string;
  messages: OpenAIMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stream?: boolean;
  tools?: Array<{
    type: 'function';
    function: {
      name: string;
      description?: string;
      parameters: Record<string, unknown>;
    };
  }>;
  tool_choice?: 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
  response_format?: { type: 'json_object' | 'text' };
  reasoning_effort?: 'low' | 'medium' | 'high';
  thinking?: { type: 'enabled' | 'disabled' };
}

interface OpenAIEmbeddingResponse {
  object: string;
  data: Array<{
    object: string;
    embedding: number[];
    index: number;
  }>;
  model: string;
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

interface OpenAIEmbeddingRequest {
  model: string;
  input: string | string[];
  encoding_format?: 'float' | 'base64';
}

interface OpenAIUsageResponse {
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

interface OpenAIUsageRequest {
  model: string;
  messages: OpenAIMessage[];
}

/**
 * Converts Gemini content format to OpenAI message format
 */
function geminiToOpenAIMessages(contents: Content[]): OpenAIMessage[] {
  const messages: OpenAIMessage[] = [];
  
  for (const content of contents) {
    if (!content.parts || !Array.isArray(content.parts)) {
      continue;
    }
    
    const textParts = content.parts
      .filter((part): part is { text: string } => 
        typeof part === 'object' && 'text' in part && typeof part.text === 'string'
      )
      .map(part => part.text);
    
    if (textParts.length === 0) {
      continue;
    }
    
    const text = textParts.join('');
    
    if (content.role === 'user') {
      messages.push({
        role: 'user',
        content: text,
      });
    } else if (content.role === 'model') {
      messages.push({
        role: 'assistant',
        content: text,
      });
    }
  }
  
  return messages;
}

/**
 * Converts OpenAI response to Gemini format
 */
function openAIToGeminiResponse(
  response: OpenAIChatCompletionResponse,
): GenerateContentResponse {
  const choice = response.choices[0];
  if (!choice) {
    throw new Error('No choices in OpenAI response');
  }
  
  const parts: Part[] = [];
  if (choice.message.content) {
    parts.push({ text: choice.message.content });
  }
  
  // Handle tool calls
  if (choice.message.tool_calls && choice.message.tool_calls.length > 0) {
    for (const toolCall of choice.message.tool_calls) {
      parts.push({
        functionCall: {
          name: toolCall.function.name,
          args: JSON.parse(toolCall.function.arguments),
        },
      });
    }
  }
  
  const result: GenerateContentResponse = {
    candidates: [
      {
        content: {
          role: 'model',
          parts,
        },
        finishReason: mapFinishReason(choice.finish_reason),
        index: choice.index,
      },
    ],
    usageMetadata: response.usage
      ? {
          promptTokenCount: response.usage.prompt_tokens,
          candidatesTokenCount: response.usage.completion_tokens,
          totalTokenCount: response.usage.total_tokens,
        }
      : undefined,
  };
  
  return result;
}

function mapFinishReason(finishReason: string | null): string {
  switch (finishReason) {
    case 'stop':
      return 'STOP';
    case 'length':
      return 'MAX_TOKENS';
    case 'tool_calls':
      return 'STOP';
    case 'content_filter':
      return 'SAFETY';
    default:
      return 'OTHER';
  }
}

export class OpenCodeGOContentGenerator implements ContentGenerator {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly model: string;
  private readonly headers: Record<string, string>;

  userTier?: UserTierId;
  userTierName?: string;

  constructor(
    baseUrl: string,
    apiKey: string,
    model: string,
    customHeaders?: Record<string, string>,
  ) {
    this.baseUrl = baseUrl.replace(/\/$/, ''); // Remove trailing slash
    this.apiKey = apiKey;
    this.model = model;
    this.headers = {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`,
      ...customHeaders,
    };
  }

  async generateContent(
    request: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const messages = geminiToOpenAIMessages(request.contents);
    
    // Add system instruction if present
    if (request.config?.systemInstruction) {
      let systemText = '';
      if (typeof request.config.systemInstruction === 'string') {
        systemText = request.config.systemInstruction;
      } else if ('parts' in request.config.systemInstruction) {
        systemText = request.config.systemInstruction.parts
          ?.filter((p): p is { text: string } => 
            typeof p === 'object' && 'text' in p && typeof p.text === 'string'
          )
          .map(p => p.text)
          .join('') || '';
      }
      
      if (systemText) {
        messages.unshift({
          role: 'system',
          content: systemText,
        });
      }
    }
    
    const openAIRequest: OpenAIChatCompletionRequest = {
      model: this.model,
      messages,
      stream: false,
    };
    
    // Map Gemini config to OpenAI config
    if (request.config) {
      if (request.config.temperature !== undefined) {
        openAIRequest.temperature = request.config.temperature;
      }
      if (request.config.topP !== undefined) {
        openAIRequest.top_p = request.config.topP;
      }
      if (request.config.maxOutputTokens !== undefined) {
        openAIRequest.max_tokens = request.config.maxOutputTokens;
      }
      
      // Handle response format for JSON
      if (request.config.responseJsonSchema || request.config.responseMimeType === 'application/json') {
        openAIRequest.response_format = { type: 'json_object' };
      }
      
      // Handle tools
      if (request.config.tools && request.config.tools.length > 0) {
        openAIRequest.tools = request.config.tools.map(tool => ({
          type: 'function' as const,
          function: {
            name: tool.functionDeclarations?.name || '',
            description: tool.functionDeclarations?.description,
            parameters: tool.functionDeclarations?.parameters as Record<string, unknown> || {},
          },
        }));
        
        openAIRequest.tool_choice = 'auto';
      }
    }
    
    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify(openAIRequest),
      signal: request.config?.abortSignal,
    });
    
    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenCodeGO API error (${response.status}): ${errorText}`);
    }
    
    const data = await response.json() as OpenAIChatCompletionResponse;
    return openAIToGeminiResponse(data);
  }

  async generateContentStream(
    request: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const messages = geminiToOpenAIMessages(request.contents);
    
    // Add system instruction if present
    if (request.config?.systemInstruction) {
      let systemText = '';
      if (typeof request.config.systemInstruction === 'string') {
        systemText = request.config.systemInstruction;
      } else if ('parts' in request.config.systemInstruction) {
        systemText = request.config.systemInstruction.parts
          ?.filter((p): p is { text: string } => 
            typeof p === 'object' && 'text' in p && typeof p.text === 'string'
          )
          .map(p => p.text)
          .join('') || '';
      }
      
      if (systemText) {
        messages.unshift({
          role: 'system',
          content: systemText,
        });
      }
    }
    
    const openAIRequest: OpenAIChatCompletionRequest = {
      model: this.model,
      messages,
      stream: true,
    };
    
    // Map Gemini config to OpenAI config
    if (request.config) {
      if (request.config.temperature !== undefined) {
        openAIRequest.temperature = request.config.temperature;
      }
      if (request.config.topP !== undefined) {
        openAIRequest.top_p = request.config.topP;
      }
      if (request.config.maxOutputTokens !== undefined) {
        openAIRequest.max_tokens = request.config.maxOutputTokens;
      }
      
      if (request.config.responseJsonSchema || request.config.responseMimeType === 'application/json') {
        openAIRequest.response_format = { type: 'json_object' };
      }
      
      if (request.config.tools && request.config.tools.length > 0) {
        openAIRequest.tools = request.config.tools.map(tool => ({
          type: 'function' as const,
          function: {
            name: tool.functionDeclarations?.name || '',
            description: tool.functionDeclarations?.description,
            parameters: tool.functionDeclarations?.parameters as Record<string, unknown> || {},
          },
        }));
        
        openAIRequest.tool_choice = 'auto';
      }
    }
    
    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify(openAIRequest),
      signal: request.config?.abortSignal,
    });
    
    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenCodeGO API error (${response.status}): ${errorText}`);
    }
    
    if (!response.body) {
      throw new Error('No response body received');
    }
    
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    
    return (async function* (): AsyncGenerator<GenerateContentResponse> {
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() || '';
          
          for (const line of lines) {
            const trimmedLine = line.trim();
            if (!trimmedLine || trimmedLine.startsWith(':')) {
              continue;
            }
            
            if (trimmedLine === 'data: [DONE]') {
              return;
            }
            
            if (trimmedLine.startsWith('data: ')) {
              const dataStr = trimmedLine.slice(6);
              try {
                const chunk = JSON.parse(dataStr) as OpenAIChatCompletionResponse;
                if (chunk.choices && chunk.choices.length > 0) {
                  yield openAIToGeminiResponse(chunk);
                }
              } catch (e) {
                // Skip malformed JSON chunks
                console.error('Failed to parse SSE chunk:', e);
              }
            }
          }
        }
      } finally {
        reader.releaseLock();
      }
    })();
  }

  async countTokens(request: CountTokensParameters): Promise<CountTokensResponse> {
    const messages = geminiToOpenAIMessages(request.contents);
    
    const openAIRequest: OpenAIUsageRequest = {
      model: this.model,
      messages,
    };
    
    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify(openAIRequest),
    });
    
    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenCodeGO API error (${response.status}): ${errorText}`);
    }
    
    const data = await response.json() as OpenAIUsageResponse;
    
    return {
      totalTokens: data.usage.total_tokens,
    };
  }

  async embedContent(request: EmbedContentParameters): Promise<EmbedContentResponse> {
    let input: string | string[];
    if (typeof request.contents === 'string') {
      input = request.contents;
    } else if (Array.isArray(request.contents)) {
      input = request.contents.map(c => {
        if (typeof c === 'string') return c;
        if ('parts' in c && c.parts) {
          return c.parts
            .filter((p): p is { text: string } => 
              typeof p === 'object' && 'text' in p && typeof p.text === 'string'
            )
            .map(p => p.text)
            .join('');
        }
        return '';
      }).filter(Boolean);
    } else {
      input = '';
    }
    
    const openAIRequest: OpenAIEmbeddingRequest = {
      model: this.model,
      input,
      encoding_format: 'float',
    };
    
    const response = await fetch(`${this.baseUrl}/embeddings`, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify(openAIRequest),
    });
    
    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenCodeGO API error (${response.status}): ${errorText}`);
    }
    
    const data = await response.json() as OpenAIEmbeddingResponse;
    
    const embeddings = data.data.map(item => ({
      values: item.embedding,
    }));
    
    return {
      embeddings,
    };
  }
}
