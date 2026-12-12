# Single sign-on (SAML)

Keywords: SSO, SAML, Okta, Azure AD, identity provider, sign in, log in, login

## Setting up single sign-on

Admins set up single sign-on in Settings > Security > Single sign-on. Copy our sign-in URL and certificate into your
identity provider, then paste your provider's metadata URL into the same page. Test with one account before you make
single sign-on required.

## "SAML response invalid"

This error usually means the certificate in your identity provider doesn't match ours, often after a certificate was
renewed or a new app was created in the identity provider. Download the current certificate from Settings > Security >
Single sign-on and upload it to your identity provider. If everyone is locked out, an admin can still sign in with a
password at the /admin-login page.
