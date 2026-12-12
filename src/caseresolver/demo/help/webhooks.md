# Webhooks

Keywords: webhook, endpoint, delivery, deliveries, callback, sync, failed, signature

## Setting up a webhook

Add a webhook in Settings > Developers > Webhooks: give the URL of your endpoint and choose the events to send.

## Deliveries failing

A delivery counts as failed when your endpoint doesn't answer with a 2xx status within 10 seconds. Check the delivery
log in Settings > Developers > Webhooks for the status we received. Endpoints behind a firewall must allow our sending
addresses, listed on the same page. Failed deliveries are retried 5 times over 2 hours.
