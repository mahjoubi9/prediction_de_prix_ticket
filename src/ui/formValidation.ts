type InteractionState = {
  hasInteracted: boolean;
  hasBlurred: boolean;
};

function isFormControl(target: EventTarget | null): target is HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement
  );
}

/**
 * Synchronize aria-describedby with an element's associated error container
 * only while the error is visible, preventing screen readers from announcing hidden errors.
 */
function linkError(el: HTMLElement, shown: boolean): void {
  const errorId = el.dataset.error;
  if (!errorId) return;
  const ids = (el.getAttribute('aria-describedby') || '')
    .split(/\s+/)
    .filter((id) => id && id !== errorId);
  if (shown) ids.push(errorId);
  if (ids.length > 0) {
    el.setAttribute('aria-describedby', ids.join(' '));
  } else {
    el.removeAttribute('aria-describedby');
  }
}

function spokenText(node: HTMLElement): string {
  const copy = node.cloneNode(true) as HTMLElement;
  copy.querySelectorAll('[aria-hidden="true"]').forEach((n) => n.remove());
  copy.querySelectorAll('[role="img"][aria-label]').forEach((n) => {
    const label = n.getAttribute('aria-label') ?? '';
    n.replaceWith(`${label}: `);
  });
  return (copy.textContent ?? '').replace(/\s+/g, ' ').trim();
}

/**
 * Attach accessible validation behavior to a form:
 * - Uses native :user-invalid when supported (and WeakMap fallback otherwise).
 * - Keeps aria-invalid and aria-describedby synchronized after interaction.
 * - Announces newly surfaced field errors via a single polite live region.
 */
export function initAccessibleValidation(form: HTMLFormElement): {
  syncControl: (el: HTMLElement, announce?: boolean) => void;
} {
  const supportsUserInvalid =
    typeof CSS !== 'undefined' &&
    typeof CSS.supports === 'function' &&
    CSS.supports('selector(:user-invalid)');

  const announcer = document.createElement('div');
  announcer.setAttribute('aria-live', 'polite');
  announcer.classList.add('visually-hidden');
  document.body.append(announcer);

  let announceTimer: ReturnType<typeof setTimeout> | undefined;
  let announcedField: HTMLElement | null = null;

  const flagged = new WeakSet<HTMLElement>();
  const announced = new WeakSet<HTMLElement>();
  const dirtyState = new WeakMap<HTMLElement, InteractionState>();

  const announceError = (el: HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement): void => {
    const errorId = el.dataset.error;
    if (!errorId) return;
    const errorEl = document.getElementById(errorId);
    if (!errorEl) return;

    const label = el.labels?.[0] ? `${spokenText(el.labels[0])}: ` : '';
    clearTimeout(announceTimer);
    announcer.textContent = '';
    announcedField = el;
    announceTimer = setTimeout(() => {
      announcer.textContent = label + spokenText(errorEl);
    }, 500);
  };

  const syncControl = (target: HTMLElement, announce = false): void => {
    if (!isFormControl(target)) return;

    const isInvalid = supportsUserInvalid
      ? target.matches(':user-invalid')
      : target.classList.contains('user-invalid-fallback');

    if (isInvalid) {
      const errorId = target.dataset.error;
      const errorEl = errorId ? document.getElementById(errorId) : null;
      if (errorEl && target.validationMessage) {
        const textNode = errorEl.querySelector('.error-text');
        if (textNode) {
          textNode.textContent = target.validationMessage;
        }
      }
      if (announce && !announced.has(target)) {
        announceError(target);
        announced.add(target);
      }
      target.setAttribute('aria-invalid', 'true');
      linkError(target, true);
      flagged.add(target);
    } else if (flagged.has(target) || target.getAttribute('aria-invalid') !== 'true') {
      target.setAttribute('aria-invalid', 'false');
      linkError(target, false);
      flagged.delete(target);
      announced.delete(target);
      if (announcedField === target) {
        clearTimeout(announceTimer);
        announcer.textContent = '';
      }
    }
  };

  const updateFallbackState = (
    control: HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement,
    announce: boolean
  ): void => {
    const isValid = control.validity.valid;
    control.classList.toggle('user-invalid-fallback', !isValid);
    control.classList.toggle('user-valid-fallback', isValid);
    syncControl(control, announce);
  };

  form.querySelectorAll('input, select, textarea').forEach((el) => {
    if (el instanceof HTMLElement) {
      el.setAttribute('aria-invalid', 'false');
      syncControl(el);
    }
  });

  if (supportsUserInvalid) {
    form.addEventListener(
      'blur',
      (e) => {
        if (e.target instanceof HTMLElement) syncControl(e.target, true);
      },
      true
    );
    form.addEventListener('input', (e) => {
      if (e.target instanceof HTMLElement && e.target.hasAttribute('aria-invalid')) {
        syncControl(e.target);
      }
    });
    form.addEventListener(
      'change',
      (e) => {
        if (e.target instanceof HTMLElement) syncControl(e.target, true);
      },
      true
    );
    form.addEventListener(
      'invalid',
      (e) => {
        if (e.target instanceof HTMLElement) {
          announced.add(e.target);
          syncControl(e.target);
        }
      },
      true
    );
    form.addEventListener(
      'reset',
      () => {
        setTimeout(() => {
          Array.from(form.elements).forEach((el) => {
            if (el instanceof HTMLElement) syncControl(el);
          });
        });
      },
      true
    );
  } else {
    const handleFallback = (event: Event): void => {
      if (event.type === 'reset') {
        Array.from(form.elements).forEach((control) => {
          if (isFormControl(control)) {
            dirtyState.delete(control);
            control.classList.remove('user-invalid-fallback', 'user-valid-fallback');
            control.setAttribute('aria-invalid', 'false');
            linkError(control, false);
          }
        });
        return;
      }

      const target = event.target;
      if (!isFormControl(target)) return;

      if (event.type === 'invalid') {
        dirtyState.set(target, { hasInteracted: true, hasBlurred: true });
        announced.add(target);
        updateFallbackState(target, false);
        return;
      }

      if (event.type === 'input' || event.type === 'change') {
        const state = dirtyState.get(target) ?? { hasInteracted: false, hasBlurred: false };
        state.hasInteracted = true;
        dirtyState.set(target, state);
        if (state.hasBlurred || event.type === 'change') {
          updateFallbackState(target, event.type === 'change');
        }
      } else if (event.type === 'blur') {
        const state = dirtyState.get(target) ?? { hasInteracted: false, hasBlurred: false };
        state.hasBlurred = true;
        dirtyState.set(target, state);
        if (state.hasInteracted) {
          updateFallbackState(target, true);
        }
      }
    };

    form.addEventListener('blur', handleFallback, true);
    form.addEventListener('input', handleFallback);
    form.addEventListener('change', handleFallback, true);
    form.addEventListener('invalid', handleFallback, true);
    form.addEventListener('reset', handleFallback, true);
  }

  return { syncControl };
}
