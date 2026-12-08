import { NextFunction, Response, Router } from 'express';
import { Container } from 'inversify';
import { AuthMiddleware } from '../../../libs/middlewares/auth.middleware';
import { AuthenticatedUserRequest } from '../../../libs/middlewares/types';
import { requireScopes } from '../../../libs/middlewares/require-scopes.middleware';
import { OAuthScopeNames } from '../../../libs/enums/oauth-scopes.enum';
import { AIServiceCommand } from '../../../libs/commands/ai_service/ai.service.command';
import { HttpMethod } from '../../../libs/enums/http-methods.enum';
import { handleBackendError } from '../../../libs/errors/backend-error';
import { AppConfig } from '../../tokens_manager/config/config';

const TIMEOUT_MS = 20_000;

/**
 * The memory viewer's reads of what WeftMem has stored for the caller.
 *
 * Read-only on purpose: every route is a GET. The query service takes the
 * user and organization from the caller's own token, so nothing here (and
 * nothing in the query string) can name another person's memory.
 */
export function createWeftmemRouter(container: Container): Router {
  const router = Router();
  const authMiddleware = container.get<AuthMiddleware>('AuthMiddleware');
  const appConfig = container.get<AppConfig>('AppConfig');

  // `type` may repeat (?type=fact&type=observation), so the query string is
  // rebuilt here rather than squeezed through a single-valued map.
  const queryString = (req: AuthenticatedUserRequest): string => {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(req.query)) {
      const values = Array.isArray(value) ? value : [value];
      for (const item of values) {
        if (typeof item === 'string') params.append(key, item);
      }
    }
    const text = params.toString();
    return text ? `?${text}` : '';
  };

  const forward =
    (path: (req: AuthenticatedUserRequest) => string, action: string) =>
    async (
      req: AuthenticatedUserRequest,
      res: Response,
      next: NextFunction,
    ) => {
      try {
        const response = await new AIServiceCommand<unknown>({
          uri: `${appConfig.aiBackend}/api/v1/weftmem${path(req)}${queryString(req)}`,
          method: HttpMethod.GET,
          headers: { Authorization: req.headers.authorization ?? '' },
          timeoutMs: TIMEOUT_MS,
          maxAttempts: 1,
        }).execute();
        if (response.statusCode >= 400) {
          throw handleBackendError(
            { response: { status: response.statusCode, data: response.data } },
            action,
          );
        }
        res.status(200).json(response.data);
      } catch (error) {
        next(handleBackendError(error, action));
      }
    };

  const guard = [
    authMiddleware.authenticate.bind(authMiddleware),
    requireScopes(OAuthScopeNames.CONVERSATION_READ),
  ];

  router.get('/stats', ...guard, forward(() => '/stats', 'Reading memory stats'));
  router.get(
    '/memories',
    ...guard,
    forward(() => '/memories', 'Listing memories'),
  );
  router.get(
    '/memories/:memoryId',
    ...guard,
    forward(
      (req) => `/memories/${encodeURIComponent(String(req.params.memoryId))}`,
      'Reading a memory',
    ),
  );
  router.get(
    '/entities',
    ...guard,
    forward(() => '/entities', 'Listing memory entities'),
  );
  router.get('/graph', ...guard, forward(() => '/graph', 'Reading the memory graph'));

  return router;
}
