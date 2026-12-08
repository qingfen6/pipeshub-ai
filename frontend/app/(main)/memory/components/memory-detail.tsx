'use client';

import { useEffect, useState } from 'react';
import { Box, Flex, IconButton, Text } from '@radix-ui/themes';
import { useTranslation } from 'react-i18next';
import { MaterialIcon } from '@/app/components/ui/MaterialIcon';
import { MemoryApi } from '../api';
import { formatMemoryDate } from '../format';
import type { MemoryDetail as Detail, MemoryItem } from '../types';
import { TypeBadge } from './memory-row';

interface MemoryDetailProps {
  memoryId: string;
  onClose: () => void;
  /** Open another memory (a source, a derived one, an older version). */
  onSelect: (id: string) => void;
}

function Section({ title, items, onSelect }: { title: string; items: MemoryItem[]; onSelect: (id: string) => void }) {
  const { i18n } = useTranslation();
  if (items.length === 0) return null;
  return (
    <Box>
      <Text size="1" weight="medium" style={{ color: 'var(--slate-9)' }}>
        {title}
      </Text>
      <Flex direction="column" gap="1" mt="1">
        {items.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => onSelect(item.id)}
            style={{
              all: 'unset',
              cursor: 'pointer',
              display: 'block',
              padding: 'var(--space-2)',
              borderRadius: 'var(--radius-2)',
              border: '1px solid var(--olive-4)',
            }}
          >
            <Flex align="center" gap="2" mb="1">
              <TypeBadge type={item.type} />
              <Text size="1" color="gray">
                {[formatMemoryDate(item.date, i18n.language), item.speaker].filter(Boolean).join(' · ')}
              </Text>
            </Flex>
            <Text size="2" style={{ overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>
              {item.text}
            </Text>
          </button>
        ))}
      </Flex>
    </Box>
  );
}

export function MemoryDetail({ memoryId, onClose, onSelect }: MemoryDetailProps) {
  const { t, i18n } = useTranslation();
  const [detail, setDetail] = useState<Detail | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    setFailed(false);
    MemoryApi.get(memoryId)
      .then((value) => {
        if (!cancelled) setDetail(value);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [memoryId]);

  const item = detail?.item;
  return (
    <Flex direction="column" gap="3" p="3" data-testid="memory-detail">
      <Flex align="center" justify="between">
        <Text size="2" weight="medium">
          {t('memory.detail.title', { defaultValue: 'Memory' })}
        </Text>
        <IconButton
          variant="ghost"
          color="gray"
          size="1"
          onClick={onClose}
          aria-label={t('memory.detail.close', { defaultValue: 'Close' })}
        >
          <MaterialIcon name="close" size={16} />
        </IconButton>
      </Flex>
      {failed && (
        <Text size="2" color="red">
          {t('memory.detail.loadFailed', { defaultValue: "Couldn't load this memory." })}
        </Text>
      )}
      {!failed && !detail && (
        <Text size="2" color="gray">
          {t('memory.loading', { defaultValue: 'Loading…' })}
        </Text>
      )}
      {detail && item && (
        <>
          <Flex align="center" gap="2" wrap="wrap">
            <TypeBadge type={item.type} />
            <Text size="1" color="gray">
              {[formatMemoryDate(item.date, i18n.language), item.speaker].filter(Boolean).join(' · ')}
            </Text>
          </Flex>
          <Text size="2" style={{ overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>
            {item.text}
          </Text>
          <Section
            title={t('memory.detail.sources', { defaultValue: 'Read from' })}
            items={detail.sources}
            onSelect={onSelect}
          />
          <Section
            title={t('memory.detail.derived', { defaultValue: 'Led to' })}
            items={detail.derived}
            onSelect={onSelect}
          />
          <Section
            title={t('memory.detail.history', { defaultValue: 'Other versions' })}
            items={detail.history}
            onSelect={onSelect}
          />
        </>
      )}
    </Flex>
  );
}
