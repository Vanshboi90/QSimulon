import { useState, useEffect, useCallback, useRef } from 'react';

/**
 * Reusable hook to handle panel collapse state and drag-resizing with pointer events & persistence.
 */
export const useResizablePanel = ({
  storageKeyPrefix,
  defaultWidth = 260,
  minWidth = 220,
  maxWidth = 480,
  defaultCollapsed = false,
}) => {
  const widthKey = storageKeyPrefix ? `${storageKeyPrefix}.width` : null;
  const collapsedKey = storageKeyPrefix ? `${storageKeyPrefix}.collapsed` : null;

  // Safe localStorage helper
  const getInitialState = (key, fallback) => {
    if (typeof window === 'undefined' || !key) return fallback;
    try {
      const stored = localStorage.getItem(key);
      if (stored !== null) {
        return JSON.parse(stored);
      }
    } catch (e) {
      console.warn(`Failed to read ${key} from localStorage:`, e);
    }
    return fallback;
  };

  const [width, setWidth] = useState(() => getInitialState(widthKey, defaultWidth));
  const [isCollapsed, setIsCollapsed] = useState(() => getInitialState(collapsedKey, defaultCollapsed));
  const [isResizing, setIsResizing] = useState(false);

  const startXRef = useRef(0);
  const startWidthRef = useRef(width);
  const handleRef = useRef(null);

  // Persist width changes
  useEffect(() => {
    if (widthKey && typeof window !== 'undefined') {
      try {
        localStorage.setItem(widthKey, JSON.stringify(width));
      } catch (e) {
        console.warn(`Failed to save ${widthKey} to localStorage:`, e);
      }
    }
  }, [width, widthKey]);

  // Persist collapse state changes
  useEffect(() => {
    if (collapsedKey && typeof window !== 'undefined') {
      try {
        localStorage.setItem(collapsedKey, JSON.stringify(isCollapsed));
      } catch (e) {
        console.warn(`Failed to save ${collapsedKey} to localStorage:`, e);
      }
    }
  }, [isCollapsed, collapsedKey]);

  const toggleCollapse = useCallback(() => {
    setIsCollapsed((prev) => !prev);
  }, []);

  const handlePointerDown = useCallback(
    (e) => {
      // Only primary mouse button or touch
      if (e.button !== 0 && e.pointerType === 'mouse') return;

      setIsResizing(true);
      startXRef.current = e.clientX;
      startWidthRef.current = width;

      const target = e.currentTarget;
      handleRef.current = target;
      if (target.setPointerCapture) {
        try {
          target.setPointerCapture(e.pointerId);
        } catch (err) {
          // ignore potential pointer capture failures
        }
      }

      const onPointerMove = (moveEvent) => {
        const deltaX = moveEvent.clientX - startXRef.current;
        let newWidth = startWidthRef.current + deltaX;

        if (newWidth < minWidth) newWidth = minWidth;
        if (newWidth > maxWidth) newWidth = maxWidth;

        setWidth(newWidth);
      };

      const onPointerUp = (upEvent) => {
        setIsResizing(false);
        if (target.releasePointerCapture) {
          try {
            target.releasePointerCapture(upEvent.pointerId);
          } catch (err) {
            // ignore
          }
        }
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
        window.removeEventListener('pointercancel', onPointerUp);
      };

      window.addEventListener('pointermove', onPointerMove);
      window.addEventListener('pointerup', onPointerUp);
      window.addEventListener('pointercancel', onPointerUp);
    },
    [width, minWidth, maxWidth]
  );

  const handleKeyDown = useCallback(
    (e) => {
      let delta = 0;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
        delta = -10;
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
        delta = 10;
      } else if (e.key === 'Home') {
        setWidth(minWidth);
        e.preventDefault();
        return;
      } else if (e.key === 'End') {
        setWidth(maxWidth);
        e.preventDefault();
        return;
      }

      if (delta !== 0) {
        e.preventDefault();
        if (isCollapsed) setIsCollapsed(false);
        setWidth((prevWidth) => Math.min(maxWidth, Math.max(minWidth, prevWidth + delta)));
      }
    },
    [isCollapsed, minWidth, maxWidth]
  );

  return {
    width,
    setWidth,
    isCollapsed,
    setIsCollapsed,
    toggleCollapse,
    isResizing,
    handlePointerDown,
    handleKeyDown,
    minWidth,
    maxWidth,
  };
};
