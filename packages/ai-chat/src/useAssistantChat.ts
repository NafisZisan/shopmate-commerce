import { useState, useEffect, useRef, useCallback } from 'react';
import { toast } from 'sonner';
import {
  ActionProposal,
  ChatInPayload,
  ChatMessage,
  ChatOutResponse,
  Surface,
} from './types';

const STORAGE_KEY_PREFIX = 'shopmate_ai_conv_';
const GUEST_CART_STORAGE_KEY = 'shopmate_cart_token';

interface UseAssistantChatOptions {
  surface: Surface;
  apiBaseUrl?: string;
  clientKey?: string;
  initialConversationId?: string;
  persistHistory?: boolean;
}

export function useAssistantChat({
  surface,
  apiBaseUrl = '/v1/ai',
  clientKey: propClientKey,
  initialConversationId,
  persistHistory = false,
}: UseAssistantChatOptions) {
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    if (!persistHistory || typeof window === 'undefined') return [];
    try {
      const saved = localStorage.getItem(`${STORAGE_KEY_PREFIX}${surface}`);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const [conversationId, setConversationId] = useState<string>(
    () => initialConversationId || crypto.randomUUID()
  );
  const [isLoading, setIsLoading] = useState(false);
  const [isDegraded, setIsDegraded] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Resolve stable client key for guest quota tracking
  const [clientKey] = useState<string>(() => {
    if (propClientKey) return propClientKey;
    if (typeof window === 'undefined') return 'ssr_client';
    let stored = localStorage.getItem(GUEST_CART_STORAGE_KEY);
    if (!stored) {
      stored = `guest_${crypto.randomUUID()}`;
      localStorage.setItem(GUEST_CART_STORAGE_KEY, stored);
    }
    return stored;
  });

  // Sync history to localStorage when enabled
  useEffect(() => {
    if (persistHistory && typeof window !== 'undefined') {
      try {
        localStorage.setItem(
          `${STORAGE_KEY_PREFIX}${surface}`,
          JSON.stringify(messages.slice(-30))
        );
      } catch (err) {
        console.warn('Failed to persist chat messages to localStorage', err);
      }
    }
  }, [messages, persistHistory, surface]);

  const clearChat = useCallback(() => {
    setMessages([]);
    setConversationId(crypto.randomUUID());
    if (persistHistory && typeof window !== 'undefined') {
      localStorage.removeItem(`${STORAGE_KEY_PREFIX}${surface}`);
    }
  }, [persistHistory, surface]);

  const sendMessage = useCallback(
    async (text: string) => {
      const cleanText = text.trim();
      if (!cleanText || isLoading) return;

      const userMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'user',
        content: cleanText,
        timestamp: new Date().toISOString(),
      };

      setMessages((prev) => [...prev, userMsg]);
      setIsLoading(true);

      // Abort any in-flight request
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
      abortControllerRef.current = new AbortController();

      const historyPayload = messages.slice(-10).map((m) => ({
        role: m.role as 'user' | 'assistant',
        content: m.content,
      }));

      const payload: ChatInPayload = {
        message: cleanText,
        conversation_id: conversationId,
        client_key: clientKey,
        history: historyPayload,
      };

      try {
        const response = await fetch(`${apiBaseUrl}/${surface}/chat`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Cart-Token': clientKey,
          },
          credentials: 'include',
          body: JSON.stringify(payload),
          signal: abortControllerRef.current.signal,
        });

        if (response.status === 429) {
          toast.error('Daily Limit Reached', {
            description:
              'Guest message limit reached (20/day). Sign in for unlimited assistance.',
          });
          return;
        }

        if (!response.ok) {
          throw new Error(`ChatterMate gateway HTTP ${response.status}`);
        }

        const data: ChatOutResponse = await response.json();
        setIsDegraded(false);

        if (data.conversation_id) {
          setConversationId(data.conversation_id);
        }

        const assistantMsg: ChatMessage = {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: data.text,
          timestamp: new Date().toISOString(),
          products: data.products,
          actions: data.actions?.map((act) => ({ ...act, status: 'pending' })),
        };

        setMessages((prev) => [...prev, assistantMsg]);
      } catch (err: unknown) {
        if (err instanceof DOMException && err.name === 'AbortError') return;

        console.error('Chat API failure:', err);
        setIsDegraded(true);

        const errorMsg: ChatMessage = {
          id: crypto.randomUUID(),
          role: 'assistant',
          content:
            'Assistant unavailable — please browse our catalog or contact support.',
          timestamp: new Date().toISOString(),
          isError: true,
        };
        setMessages((prev) => [...prev, errorMsg]);
      } finally {
        setIsLoading(false);
      }
    },
    [apiBaseUrl, clientKey, conversationId, isLoading, messages, surface]
  );

  const confirmAction = useCallback(
    async (msgId: string, actionIndex: number, action: ActionProposal) => {
      // Mark action as executing
      setMessages((prev) =>
        prev.map((msg) => {
          if (msg.id !== msgId || !msg.actions) return msg;
          const nextActions = [...msg.actions];
          if (nextActions[actionIndex]) {
            nextActions[actionIndex] = { ...nextActions[actionIndex], status: 'executing' };
          }
          return { ...msg, actions: nextActions };
        })
      );

      try {
        const res = await fetch(`${apiBaseUrl}/${surface}/actions/confirm`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Cart-Token': clientKey,
          },
          credentials: 'include',
          body: JSON.stringify({
            action: action.action,
            payload: action.payload,
          }),
        });

        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || 'Failed to execute requested action');
        }

        setMessages((prev) =>
          prev.map((msg) => {
            if (msg.id !== msgId || !msg.actions) return msg;
            const nextActions = [...msg.actions];
            if (nextActions[actionIndex]) {
              nextActions[actionIndex] = { ...nextActions[actionIndex], status: 'confirmed' };
            }
            return { ...msg, actions: nextActions };
          })
        );

        toast.success('Action Completed', {
          description: data.message || 'The operation finished successfully.',
        });
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : 'Unknown error';
        setMessages((prev) =>
          prev.map((msg) => {
            if (msg.id !== msgId || !msg.actions) return msg;
            const nextActions = [...msg.actions];
            if (nextActions[actionIndex]) {
              nextActions[actionIndex] = { ...nextActions[actionIndex], status: 'failed' };
            }
            return { ...msg, actions: nextActions };
          })
        );
        toast.error('Action Failed', { description: message });
      }
    },
    [apiBaseUrl, clientKey, surface]
  );

  return {
    messages,
    isLoading,
    isDegraded,
    conversationId,
    clientKey,
    sendMessage,
    confirmAction,
    clearChat,
  };
}
