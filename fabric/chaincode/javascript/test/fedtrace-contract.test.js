'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const Module = require('node:module');
const test = require('node:test');
// The tests exercise contract logic with a minimal Fabric Contract base class;
// the real runtime dependency is installed when packaging chaincode.
const originalLoad = Module._load;
Module._load = function load(request, parent, isMain) {
  if (request === 'fabric-contract-api') return { Contract: class Contract {} };
  return originalLoad.call(this, request, parent, isMain);
};
const { FedTraceContract } = require('../index');
Module._load = originalLoad;

function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object') return `{${Object.keys(value).sort()
    .map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`;
  return JSON.stringify(value);
}

function context(state, txId = 'a'.repeat(64)) {
  const events = [];
  return {
    state,
    events,
    clientIdentity: { getAttributeValue: () => 'client' },
    stub: {
      getState: async (key) => Buffer.from(state.get(key) || ''),
      putState: async (key, value) => state.set(key, value.toString()),
      getTxID: () => txId,
      getTxTimestamp: async () => ({ seconds: { low: 123 } }),
      setEvent: (name, payload) => events.push({ name, payload: payload.toString() }),
    },
  };
}

test('AnchorRecord verifies Python-compatible signed bytes and stores an immutable record', async () => {
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ed25519');
  const rawPublicKey = publicKey.export({ format: 'der', type: 'spki' }).subarray(-32).toString('hex');
  const state = new Map([['member:rf_simulated_client_1', JSON.stringify({
    memberId: 'rf_simulated_client_1', publicKeyHex: rawPublicKey, roles: ['contribution'],
  })]]);
  const record = {
    record_type: 'contribution', run_id: 'rf-run', signer: 'rf_simulated_client_1',
    contribution_id: 'r001:rf_simulated_client_1',
  };
  const canonicalPayload = canonical(record);
  const signature = crypto.sign(null, Buffer.from(canonicalPayload), privateKey).toString('hex');
  const ctx = context(state);
  const result = JSON.parse(await new FedTraceContract().AnchorRecord(ctx, canonicalPayload, signature));
  assert.equal(result.key, 'rf-run:contribution:r001:rf_simulated_client_1');
  assert.equal(result.transaction_id, 'a'.repeat(64));
  assert.equal(JSON.parse(state.get(result.key)).record.signature, signature);
  assert.equal(ctx.events.length, 1);
});

test('AnchorRecord rejects unauthorized and invalid signatures', async () => {
  const { publicKey } = crypto.generateKeyPairSync('ed25519');
  const rawPublicKey = publicKey.export({ format: 'der', type: 'spki' }).subarray(-32).toString('hex');
  const state = new Map([['member:rf_server', JSON.stringify({
    memberId: 'rf_server', publicKeyHex: rawPublicKey, roles: ['model'],
  })], ['member:rf_simulated_client_1', JSON.stringify({
    memberId: 'rf_simulated_client_1', publicKeyHex: rawPublicKey, roles: ['contribution'],
  })]]);
  const record = { record_type: 'contribution', run_id: 'rf-run', signer: 'rf_server', contribution_id: 'c1' };
  const ctx = context(state);
  await assert.rejects(new FedTraceContract().AnchorRecord(ctx, canonical(record), '0'.repeat(128)), /not authorized/);
  record.signer = 'rf_simulated_client_1';
  await assert.rejects(new FedTraceContract().AnchorRecord(ctx, canonical(record), '0'.repeat(128)), /Invalid record signature/);
});
