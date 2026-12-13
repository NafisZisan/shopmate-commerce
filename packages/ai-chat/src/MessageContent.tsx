import React from 'react';

interface MessageContentProps {
  content: string;
}

export const MessageContent: React.FC<MessageContentProps> = ({ content }) => {
  // Strip out any accidental action JSON blocks from visible prose
  const sanitized = content.replace(/
