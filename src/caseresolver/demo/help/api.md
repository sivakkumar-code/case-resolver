# Using the API

Keywords: API, REST, endpoint, API key, token, developer, pagination, page, results, rate limit

## API keys

Create an API key in Settings > Developers. Send it in the Authorization header as "Bearer <key>". Keys have the
permissions of the person who created them.

## Pagination

List endpoints, such as /projects, return 100 results per page. When there are more, the response includes a
next_cursor value: send it as the cursor parameter to get the next page. When next_cursor is empty, you have every
result.

## Rate limits

Each API key can make 600 requests a minute. Above that, the API answers 429 Too Many Requests with a Retry-After
header saying how many seconds to wait.
