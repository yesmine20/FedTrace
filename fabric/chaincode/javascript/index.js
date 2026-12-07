'use strict';

const { Contract } = require('fabric-contract-api');
const crypto = require('node:crypto');

const PUBKEY_SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');

function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).filter((key) => key !== 'signature').sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function sha256(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}

class FedTraceContract extends Contract {
  async RegisterMember(ctx, memberId, publicKeyHex, rolesJson) {
    const identity = ctx.clientIdentity;
    if (identity.getAttributeValue('hf.Type') !== 'admin') {
      throw new Error('Only an MSP administrator may register FedTrace members');
    }
    if (!/^[a-zA-Z0-9_-]{1,80}$/.test(memberId) || !/^[0-9a-f]{64}$/.test(publicKeyHex)) {
      throw new Error('Invalid member ID or Ed25519 public key');
    }
    const roles = JSON.parse(rolesJson);
    if (!Array.isArray(roles) || roles.some((r) => !['contribution', 'model', 'decision'].includes(r))) {
      throw new Error('Invalid member roles');
    }
    const key = `member:${memberId}`;
    if ((await ctx.stub.getState(key)).length) throw new Error('Member already exists');
    await ctx.stub.putState(key, Buffer.from(JSON.stringify({ memberId, publicKeyHex, roles })));
    return key;
  }

  async AnchorRecord(ctx, canonicalJson, signature) {
    // Verify the exact compact JSON bytes signed by Python. This avoids
    // cross-language formatting changes for integral floating-point values.
    const record = JSON.parse(canonicalJson);
    record.signature = signature;
    const kind = record.record_type;
    if (!['contribution', 'model', 'decision'].includes(kind)) throw new Error('Unsupported record type');
    if (!record.run_id || !record.signer || !record.signature) throw new Error('Missing run, signer or signature');
    if (!/^[0-9a-f]{128}$/.test(signature)) throw new Error('Malformed Ed25519 signature');
    const memberBytes = await ctx.stub.getState(`member:${record.signer}`);
    if (!memberBytes.length) throw new Error('Unknown signer');
    const member = JSON.parse(memberBytes.toString());
    if (!member.roles.includes(kind)) throw new Error('Signer is not authorized for this record type');
    const publicKey = crypto.createPublicKey({
      key: Buffer.concat([PUBKEY_SPKI_PREFIX, Buffer.from(member.publicKeyHex, 'hex')]),
      format: 'der', type: 'spki',
    });
    if (!crypto.verify(null, Buffer.from(canonicalJson, 'utf8'), publicKey, Buffer.from(signature, 'hex'))) {
      throw new Error('Invalid record signature');
    }
    const businessId = kind === 'contribution' ? record.contribution_id
      : kind === 'model' ? record.round_id : record.decision_id;
    if (!businessId) throw new Error('Missing record business identifier');
    const key = `${record.run_id}:${kind}:${businessId}`;
    if ((await ctx.stub.getState(key)).length) throw new Error('Record already anchored');
    const tx = {
      record, record_hash: sha256(canonicalJson),
      tx_id: ctx.stub.getTxID(), timestamp: (await ctx.stub.getTxTimestamp()).seconds.low,
    };
    await ctx.stub.putState(key, Buffer.from(JSON.stringify(tx)));
    await ctx.stub.setEvent('FedTraceRecordAnchored', Buffer.from(JSON.stringify({ key, kind, run_id: record.run_id })));
    return JSON.stringify({ key, transaction_id: ctx.stub.getTxID() });
  }

  async VerifyModel(ctx, modelHash) {
    const iterator = await ctx.stub.getStateByRange('', '\uffff');
    try {
      while (true) {
        const result = await iterator.next();
        if (result.value) {
          try {
            const tx = JSON.parse(result.value.value.toString());
            if (tx.record && tx.record.record_type === 'model' && tx.record.model_hash === modelHash) {
              return 'certified';
            }
          } catch (_) { /* Ignore unrelated state entries. */ }
        }
        if (result.done) break;
      }
      return 'unknown';
    } finally { await iterator.close(); }
  }

  async VerifyDecision(ctx, decisionId) {
    const iterator = await ctx.stub.getStateByRange('', '\uffff');
    try {
      while (true) {
        const result = await iterator.next();
        if (result.value) {
          try {
            const tx = JSON.parse(result.value.value.toString());
            if (tx.record && tx.record.record_type === 'decision' && tx.record.decision_id === decisionId) {
              return 'verified';
            }
          } catch (_) { /* Ignore unrelated state entries. */ }
        }
        if (result.done) break;
      }
      return 'unknown';
    } finally { await iterator.close(); }
  }

  async GetProvenance(ctx, modelHash, runId) {
    const iterator = await ctx.stub.getStateByRange('', '\uffff');
    const records = [];
    try {
      while (true) {
        const result = await iterator.next();
        if (result.value) {
          try {
            const tx = JSON.parse(result.value.value.toString());
            if (tx.record && tx.record.run_id === runId) records.push(tx.record);
          } catch (_) { /* Ignore unrelated state entries. */ }
        }
        if (result.done) break;
      }
    } finally { await iterator.close(); }
    const models = new Map(records.filter((r) => r.record_type === 'model')
      .map((r) => [r.round_id, r]));
    const target = [...models.values()].find((r) => r.model_hash === modelHash);
    if (!target) throw new Error('Model not found in requested run');
    const contributions = records.filter((r) => r.record_type === 'contribution');
    const rounds = [];
    let current = target;
    const visited = new Set();
    while (current && !visited.has(current.round_id)) {
      visited.add(current.round_id);
      const ids = new Set(current.contributions || []);
      rounds.push({ model: current, contributions: contributions.filter((r) => ids.has(r.contribution_id)) });
      current = models.get(current.parent_round_id);
    }
    return JSON.stringify({ rounds });
  }

  async GetRecord(ctx, runId, kind, businessId) {
    const data = await ctx.stub.getState(`${runId}:${kind}:${businessId}`);
    if (!data.length) throw new Error('Record not found');
    return data.toString();
  }

  async GetHistory(ctx, runId, kind, businessId) {
    const key = `${runId}:${kind}:${businessId}`;
    const iterator = await ctx.stub.getHistoryForKey(key);
    const history = [];
    try {
      while (true) {
        const next = await iterator.next();
        if (next.value) history.push({ tx_id: next.value.txId, is_delete: next.value.isDelete,
          value: next.value.value.toString() });
        if (next.done) break;
      }
    } finally { await iterator.close(); }
    return JSON.stringify(history);
  }
}

module.exports = { FedTraceContract };
