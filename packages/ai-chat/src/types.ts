export type Surface = 'storefront' | 'customer' | 'admin';

export interface ProductCard {
  id: string;
  title: string;
  price_cents: number;
  slug: string;
  image_url?: string;
  rating?: number;
}

export interface ActionProposal {
  action: string;
  payload: Record<string, unknown>;
  requires_confirmation: boolean;
  status?: 'pending' | 'executing' | 'confirmed' | 'failed';
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
  products?: ProductCard[];
  actions?: ActionProposal[];
  isError?: boolean;
}

export interface ChatInPayload {
  message: string;
  conversation_id?: string;
  client_key?: string;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
}

export interface ChatOutResponse {
  text: string;
  conversation_id: string;
  products: ProductCard[];
  actions: ActionProposal[];
}
