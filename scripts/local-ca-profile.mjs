const PROFILE_UUID = 'B2F6E0E1-7AD4-4F52-8E1B-85E4B1B128A0';
const CERTIFICATE_UUID = '0EC87E5C-68F6-4203-B1FE-F1180A8A6E74';

export const APPLE_CA_PROFILE_NAME = 'astra-local-ca.mobileconfig';
export const APPLE_CA_PROFILE_MIME = 'application/x-apple-aspen-config';

export const makeAppleCaProfile = (rootDer) => {
  const certificateData = Buffer.from(rootDer).toString('base64')
    .match(/.{1,68}/g)
    .map((line) => `                ${line}`)
    .join('\n');

  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>PayloadContent</key>
    <array>
        <dict>
            <key>PayloadCertificateFileName</key>
            <string>astra-local-ca.cer</string>
            <key>PayloadContent</key>
            <data>
${certificateData}
            </data>
            <key>PayloadDescription</key>
            <string>Installs the Astra private development root certificate.</string>
            <key>PayloadDisplayName</key>
            <string>Astra Local Development CA</string>
            <key>PayloadIdentifier</key>
            <string>dev.astra.local.ca.root</string>
            <key>PayloadOrganization</key>
            <string>Astra Local Development</string>
            <key>PayloadType</key>
            <string>com.apple.security.root</string>
            <key>PayloadUUID</key>
            <string>${CERTIFICATE_UUID}</string>
            <key>PayloadVersion</key>
            <integer>1</integer>
        </dict>
    </array>
    <key>PayloadDescription</key>
    <string>Trust anchor for Astra development HTTPS on this private LAN.</string>
    <key>PayloadDisplayName</key>
    <string>Astra Local Development CA</string>
    <key>PayloadIdentifier</key>
    <string>dev.astra.local.ca.profile</string>
    <key>PayloadOrganization</key>
    <string>Astra Local Development</string>
    <key>PayloadType</key>
    <string>Configuration</string>
    <key>PayloadUUID</key>
    <string>${PROFILE_UUID}</string>
    <key>PayloadVersion</key>
    <integer>1</integer>
</dict>
</plist>
`;
};
