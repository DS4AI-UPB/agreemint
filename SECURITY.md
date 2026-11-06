# Security policy

## Supported versions

Security fixes are made in the latest release of agreemint.

## Reporting a vulnerability

Do not report security problems in public issues. Use GitHub's private vulnerability reporting (the
"Report a vulnerability" button in the Security tab of the repository), or write to ana_maria.mogoase@upb.ro.
Describe the problem and the version affected and, if possible, include a file or code that reproduces it.
You can expect a first answer within a week.

## Reading untrusted files

agreemint reads annotation files, including XML. To parse XML from sources you do not trust, install the
`xml` extra (`pip install "agreemint[xml]"`), so that the files are parsed with defusedxml.
