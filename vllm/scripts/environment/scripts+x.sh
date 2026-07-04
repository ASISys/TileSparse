#!/usr/bin/env bash

find scripts -type f \( -name "*.py" -o -name "*.sh" \) -exec chmod +x {} +
