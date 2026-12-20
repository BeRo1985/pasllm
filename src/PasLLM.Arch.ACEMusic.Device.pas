(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.ACEMusic.Device;
{$i PasLLM.inc}

// Flash text and acoustic towers record their complete layer sequence against persistent device buffers.
// The same scratch ranges serve consecutive layers. Only the residual stream survives a layer boundary.
interface

uses Classes,SysUtils,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.ACEMusic.Weights;

// A device instance belongs to one checkpoint and borrows the backend and the mapped weights.
type { TPasLLMFlashDevice }
     TPasLLMFlashDevice=class
      private
       fBuffers:TStringList;
       fConstants:TStringList;
       fRows:TPasLLMInt32;
       fWidth:TPasLLMInt32;
       fInput:TPasLLMGPUBuffer;
       fBranch:TPasLLMGPUBuffer;
       fQueries:TPasLLMGPUBuffer;
       fRaw:TPasLLMGPUBuffer;
       fGate:TPasLLMGPUBuffer;
       fCore:TPasLLMGPUBuffer;
       fMixed:TPasLLMGPUBuffer;
       fBatches:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fPosition:TPasLLMInt32;
       fVisit:string;
       fLoopProjection:TPasLLMGPUBuffer;
       fInitial:TPasLLMGPUBuffer;
       fGain:TPasLLMGPUBuffer;
       fDecay:TPasLLMGPUBuffer;
       fEpsilon:TPasLLMFloat;
       // Every visit projects the decayed state orthogonally to the same write.
       procedure Inject(const aFirst:boolean);
       // The three attention variants share the same online softmax.
       procedure Attend(const aKeys,aValues,aOutput:TPasLLMGPUBuffer;
                        const aHead,aStart,aPosition,aLength:TPasLLMInt32;const aCausal,aRefine:boolean);
       // The two keys and values are shared by eight query heads.
       procedure Attention(const aPrefix:string;const aCausal:boolean);
       // A full acoustic window starts with an empty recurrent matrix.
       procedure Delta(const aPrefix:string;const aReverse:boolean);
       // The refiner only reads queries which belong to audio rows.
       procedure Refine(const aPrefix:string;const aStart,aHead:TPasLLMInt32);
      protected
       fGPU:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fWeights:TPasLLMFlashWeights;
       fHidden:TPasLLMGPUBuffer;
       // A named range can grow before its first use in a batch.
       function Buffer(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
       // Immutable parameters are uploaded once.
       function ConstantBuffer(const aName:string;const aCount:TPasLLMInt32;const aPacked:boolean=false;
                               const aValues:pointer=nil):TPasLLMGPUBuffer;
       // All commands in a batch run in order with device memory dependencies.
       procedure RecordPass(const aName:TPasLLMUTF8String;const aBuffers:array of TPasLLMGPUBuffer;
                            const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                            const aX:TPasLLMInt32;const aY:TPasLLMInt32=1);
       // A submit waits for the entire recorded sequence.
       procedure Finish(const aSubmit:boolean);
       // The projection accepts a packed row matrix or a pretransposed FP32 convolution.
       procedure Project(const aName:string;const aSource,aOutput:TPasLLMGPUBuffer;
                         const aRows,aInputs,aOutputs:TPasLLMInt32;const aBias:boolean=false;
                         const aMatrix:TPasLLMGPUBuffer=nil);
       // The row operation can add a branch to a slice of the persistent stream.
       procedure Map(const aSource,aOther,aTarget:TPasLLMGPUBuffer;const aCount,aWidth,aMode:TPasLLMInt32;
                     const aReverse:boolean=false;const aOffset:TPasLLMInt32=0);
       // A compact list of token IDs selects rows on the device.
       procedure Embed(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                       const aVocab,aWidth:TPasLLMInt32;const aOutput:TPasLLMGPUBuffer);
       // Scratch allocations precede every reference to the hidden rows.
       procedure Reserve(const aRows,aWidth:TPasLLMInt32);
       // The prefix length distinguishes the causal text encoders from the audio backbone.
       procedure Tower(const aName:string;const aStart:TPasLLMInt32);
      public
       // The context and weight provider outlive the recorder.
       constructor Create(const aGPU:TPasLLMBackendGPU;const aWeights:TPasLLMFlashWeights);
       // The instance owns the cached matrices and scratch storage.
       destructor Destroy; override;
       // Explicit host outputs are the only readback boundaries.
       function Read(const aBuffer:TPasLLMGPUBuffer;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // The repeated language block has independent state for each visit.
       procedure Configure(const aLoop:TPasLLMFlashWeights;const aDepth:TPasLLMInt32;
                           const aGain,aDecay:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat);
       // The next prompt overwrites all state from position zero.
       procedure Reset;
       // A prompt block or one token advances all layer caches in one submission.
       function Forward(const aIDs:TPasLLMInt32DynamicArray;const aInitial:TPasLLMFloatDynamicArray;
                        const aRead:boolean):TPasLLMFloatDynamicArrayDynamicArray;
       // The token is the only output of the tied projection and nucleus sampler.
       function Draw(const aFirst,aCount,aTopK:TPasLLMInt32;const aAllowEnd:boolean;
                     const aHistory:TPasLLMInt32DynamicArray;
                     const aPenalty,aTemperature,aTopP,aUniform:TPasLLMFloat):TPasLLMInt32;
       property Position:TPasLLMInt32 read fPosition;
       property Batches:TPasLLMInt32 read fBatches;
     end;

implementation

uses Math;

{ TPasLLMFlashDevice }

// Workspaces and immutable checkpoint data have separate namespaces.
constructor TPasLLMFlashDevice.Create(const aGPU:TPasLLMBackendGPU;const aWeights:TPasLLMFlashWeights);
begin
 inherited Create;
 fGPU:=aGPU;
 fContext:=aGPU.GPUContext;
 fWeights:=aWeights;
 fBuffers:=TStringList.Create;
 fBuffers.OwnsObjects:=true;
 fBuffers.Sorted:=true;
 fConstants:=TStringList.Create;
 fConstants.OwnsObjects:=true;
 fConstants.Sorted:=true;
 fConstants.CaseSensitive:=true;
end;

// No device command remains in flight after submission.
destructor TPasLLMFlashDevice.Destroy;
begin
 FreeAndNil(fBuffers);
 FreeAndNil(fConstants);
 inherited Destroy;
end;

// Each tensor has one owner even when different layers reuse its storage.
function TPasLLMFlashDevice.Buffer(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
begin
 Index:=fBuffers.IndexOf(aName);
 if Index>=0 then begin
  result:=TPasLLMGPUBuffer(fBuffers.Objects[Index]);
  if result.Size>=TPasLLMSizeUInt(aCount*4) then begin
   exit;
  end;
  fBuffers.Delete(Index);
 end;
 result:=fContext.AllocateBuffer(aCount*4,TPasLLMGPUBufferUsage.DeviceLocal);
 fBuffers.AddObject(aName,result);
end;

// Matrices retain their packed representation. Small vectors are expanded once at load time.
function TPasLLMFlashDevice.ConstantBuffer(const aName:string;const aCount:TPasLLMInt32;const aPacked:boolean;
                                          const aValues:pointer):TPasLLMGPUBuffer;
var Index,Bytes:TPasLLMInt32;
    Data:pointer;
    Values:TPasLLMFloatDynamicArray;
begin
 Index:=fConstants.IndexOf(aName);
 if Index>=0 then begin
  result:=TPasLLMGPUBuffer(fConstants.Objects[Index]);
  exit;
 end;

 // External data supplies the transposed output matrix and derived constants.
 Data:=aValues;
 if aPacked then begin
  Bytes:=aCount*2;
  if not assigned(Data) then begin
   Data:=fWeights.DeviceMatrix(aName,aCount);
  end;
 end else begin
  Bytes:=aCount*4;
  if not assigned(Data) then begin
   Values:=fWeights.Vector(aName,aCount);
   Data:=pointer(Values);
  end;
 end;

 // The buffer enters the cache only after a successful transfer.
 result:=fContext.AllocateBuffer(Bytes,TPasLLMGPUBufferUsage.DeviceLocal);
 try
  fContext.WriteBuffer(result,0,Data,Bytes);
  fConstants.AddObject(aName,result);
 except
  FreeAndNil(result);
  raise;
 end;

end;

// Kernel handles and their compiled pipelines belong to the context.
procedure TPasLLMFlashDevice.RecordPass(const aName:TPasLLMUTF8String;const aBuffers:array of TPasLLMGPUBuffer;
                                       const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                                       const aX,aY:TPasLLMInt32);
begin
 fGPU.RecordKernel(fContext.GetKernel(aName,[],[]),aBuffers,aNames,aValues,aX,aY);
end;

// Failed recordings are discarded before the context lock is released.
procedure TPasLLMFlashDevice.Finish(const aSubmit:boolean);
begin
 fGPU.EndKernelBatch(aSubmit);
 if aSubmit then begin
  inc(fBatches);
 end;
end;

// The caller requests an explicit output for playback, resumption or a numerical check.
function TPasLLMFlashDevice.Read(const aBuffer:TPasLLMGPUBuffer;
                                 const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=nil;
 SetLength(result,aCount);
 fContext.ReadBuffer(aBuffer,0,pointer(result),aCount*4);
end;

// Each dispatch covers a disjoint set of channels in every row.
procedure TPasLLMFlashDevice.Map(const aSource,aOther,aTarget:TPasLLMGPUBuffer;
                                const aCount,aWidth,aMode:TPasLLMInt32;const aReverse:boolean;
                                const aOffset:TPasLLMInt32);
var Groups:TPasLLMInt32;
begin
 Groups:=(aCount+255) div 256;
 RecordPass('flashops',[aSource,aOther,aTarget],['count','width','mode','reverse','offset'],
            [aCount,aWidth,aMode,ord(aReverse),aOffset],min(Groups,32768),(Groups+32767) div 32768);
end;

// One or two rows use the narrow vector reduction. Larger projections reuse a matrix tile.
procedure TPasLLMFlashDevice.Project(const aName:string;const aSource,aOutput:TPasLLMGPUBuffer;
                                    const aRows,aInputs,aOutputs:TPasLLMInt32;const aBias:boolean;
                                    const aMatrix:TPasLLMGPUBuffer);
var Matrix,Bias:TPasLLMGPUBuffer;
begin
 Matrix:=aMatrix;
 if not assigned(Matrix) then begin
  Matrix:=ConstantBuffer(aName+'.weight',aInputs*aOutputs,true);
 end;
 if aRows<=2 then begin
  RecordPass('condvector',[aSource,Matrix,aOutput],['depth','count','branches','target1','floatWeights'],
             [aInputs,aOutputs,aRows,aOutputs,ord(assigned(aMatrix))],(aOutputs+3) div 4);
 end else if ((aRows>=64) and (not assigned(aMatrix))) and
             (((aOutputs and 63)=0) and ((aInputs and 15)=0)) then begin
  RecordPass('flashproject',[aSource,Matrix,aOutput],['rows','columns','depth'],
             [aRows,aOutputs,aInputs],aOutputs div 64,(aRows+63) div 64);
 end else begin
  RecordPass('condproject',[aSource,Matrix,aOutput],['rows','columns','depth','format'],
             [aRows,aOutputs,aInputs,ord(not assigned(aMatrix))],(aOutputs+15) div 16,(aRows+15) div 16);
 end;
 if aBias then begin
  Bias:=ConstantBuffer(aName+'.bias',aOutputs);
  Map(aOutput,Bias,aOutput,aRows*aOutputs,aOutputs,3);
 end;
end;

// Invalid IDs are rejected before the shader can access the embedding table.
procedure TPasLLMFlashDevice.Embed(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                                  const aVocab,aWidth:TPasLLMInt32;const aOutput:TPasLLMGPUBuffer);
var Index,Count:TPasLLMInt32;
    IDs,Table:TPasLLMGPUBuffer;
begin
 for Index:=0 to length(aIDs)-1 do begin
  if (aIDs[Index]<0) or (aIDs[Index]>=aVocab) then begin
   raise EArgumentException.Create('Invalid Flash embedding index');
  end;
 end;
 IDs:=Buffer(aName+'.ids',length(aIDs));
 fContext.WriteBuffer(IDs,0,pointer(aIDs),length(aIDs)*4);
 Table:=ConstantBuffer(aName,aVocab*aWidth,true);
 Count:=length(aIDs)*aWidth;
 RecordPass('flashembed',[IDs,Table,aOutput],['width','count'],[aWidth,Count],(Count+255) div 256);
end;

// Query, key and value widths are common to both tower sizes.
procedure TPasLLMFlashDevice.Reserve(const aRows,aWidth:TPasLLMInt32);
begin
 fRows:=aRows;
 fWidth:=aWidth;
 fHidden:=Buffer('hidden',aRows*aWidth);
 fInput:=Buffer('input',aRows*aWidth);
 fBranch:=Buffer('branch',aRows*aWidth);
 fQueries:=Buffer('queries',aRows*2048);
 fRaw:=Buffer('raw',aRows*6144);
 fGate:=Buffer('gate',aRows*6144);
 fCore:=Buffer('core',aRows*2048);
 fMixed:=Buffer('mixed',aRows*2048);
end;

// The online reduction keeps the attention workspace independent of the context length.
procedure TPasLLMFlashDevice.Attend(const aKeys,aValues,aOutput:TPasLLMGPUBuffer;
                                   const aHead,aStart,aPosition,aLength:TPasLLMInt32;
                                   const aCausal,aRefine:boolean);
var Stride,Count,Heads:TPasLLMInt32;
begin
 Stride:=512;
 if aRefine then begin
  Stride:=2048;
 end;
 Count:=fRows-aStart;
 Heads:=2048 div aHead;
 RecordPass('attention',[fQueries,aKeys,aValues,aOutput],
            ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal',
             'columns','qOffset','qStride','kStride','vStride','yStride'],
            [aHead,Heads,Stride div aHead,aPosition,aLength,ord(aCausal),Count,aStart*2048,2048,Stride,Stride,2048],
            Heads,Count);
end;

// The output gate stays interleaved with the unnormalized queries until after attention.
procedure TPasLLMFlashDevice.Attention(const aPrefix:string;const aCausal:boolean);
var Keys,Values:TPasLLMGPUBuffer;
begin
 if fDepth>0 then begin
  Keys:=Buffer('keys'+fVisit,24576*512);
  Values:=Buffer('values'+fVisit,24576*512);
 end else begin
  Keys:=Buffer('keys',fRows*512);
  Values:=Buffer('values',fRows*512);
 end;
 Project(aPrefix+'q_proj',fInput,fRaw,fRows,fWidth,4096);
 Project(aPrefix+'k_proj',fInput,fCore,fRows,fWidth,512);
 Project(aPrefix+'v_proj',fInput,fMixed,fRows,fWidth,512);
 fGPU.RecordCopy(fMixed,Values,0,fPosition*2048,fRows*2048);

 // Only queries and keys receive the rotary position.
 RecordPass('flashnorm',[fRaw,ConstantBuffer(aPrefix+'q_norm.weight',256),fQueries],
            ['width','mode','position'],[256,1,fPosition],8,fRows);
 RecordPass('flashnorm',[fCore,ConstantBuffer(aPrefix+'k_norm.weight',256),Keys],
            ['width','mode','position','first'],[256,2,fPosition,fPosition],2,fRows);
 Attend(Keys,Values,fMixed,256,0,fPosition,fPosition+fRows,aCausal,false);
 Map(fMixed,fRaw,fMixed,fRows*2048,2048,2);
 Project(aPrefix+'o_proj',fMixed,fBranch,fRows,2048,fWidth);

end;

// One ordered update advances the entire window. The convolution reads its taps from adjacent rows.
procedure TPasLLMFlashDevice.Delta(const aPrefix:string;const aReverse:boolean);
var Alpha,Beta,Memory,Prepared,Input,History:TPasLLMGPUBuffer;
    Retained:TPasLLMInt32;
begin

 // The audio tower alternates forward and backward scans.
 Input:=fInput;
 if aReverse then begin
  Input:=fBranch;
  Map(fInput,fInput,Input,fRows*fWidth,fWidth,0,true);
 end;
 Alpha:=Buffer('alpha',fRows*16);
 Beta:=Buffer('beta',fRows*16);
 Project(aPrefix+'in_proj_qkv',Input,fRaw,fRows,fWidth,6144);
 Project(aPrefix+'in_proj_z',Input,fGate,fRows,fWidth,2048);
 Project(aPrefix+'in_proj_a',Input,Alpha,fRows,fWidth,16);
 Project(aPrefix+'in_proj_b',Input,Beta,fRows,fWidth,16);

 // Each prepared row contains the normalized vectors and the two per-head gates.
 Prepared:=Buffer('prepared',fRows*6176);
 Memory:=Buffer('memory'+fVisit,(16*128)*128);
 History:=Buffer('history'+fVisit,3*6144);
 if fPosition=0 then begin
  Map(Memory,Memory,Memory,(16*128)*128,128,6);
  if fDepth>0 then begin
   Map(History,History,History,3*6144,6144,6);
  end;
 end;
 RecordPass('flashprepare',[fRaw,ConstantBuffer(aPrefix+'conv1d.weight',6144*4),Alpha,Beta,
                            ConstantBuffer(aPrefix+'A_log',16),ConstantBuffer(aPrefix+'dt_bias',16),
                            History,Prepared,fQueries],['rows','reverse','streaming'],
            [fRows,ord(aReverse),ord(fDepth>0)],48,fRows);

 // The language model continues from the last three projected rows on the next call.
 if fDepth>0 then begin
  Retained:=max(0,3-fRows);
  if Retained>0 then begin
   Input:=Buffer('tail',2*6144);
   fGPU.RecordCopy(History,Input,fRows*24576,0,Retained*24576);
   fGPU.RecordCopy(Input,History,0,0,Retained*24576);
  end;
  fGPU.RecordCopy(fRaw,History,max(0,fRows-3)*24576,Retained*24576,(3-Retained)*24576);
 end;
 RecordPass('qwendelta',[Prepared,Memory,fCore],
            ['keyWidth','valueWidth','keyHeads','valueHeads','positions','inputStride','outputStride'],
            [128,128,16,16,fRows,6176,2048],8,16);

 // The gated output returns to the original row order before the residual addition.
 RecordPass('qwendeltagate',[fCore,fGate,ConstantBuffer(aPrefix+'norm.weight',128),fMixed],
            ['width','keyHeads','valueHeads','epsilon','coreStride','projectedStride','outputStride'],
            [128,16,16,$358637bd,2048,2048,2048],16,fRows);
 Project(aPrefix+'out_proj',fMixed,fBranch,fRows,2048,fWidth);
 if aReverse then begin
  Map(fBranch,fBranch,fInput,fRows*fWidth,fWidth,0,true);
  fGPU.RecordCopy(fInput,fBranch,0,0,(fRows*fWidth)*4);
 end;

end;

// The sixteen memory entries are shared by all audio positions.
procedure TPasLLMFlashDevice.Refine(const aPrefix:string;const aStart,aHead:TPasLLMInt32);
var Keys,Values,Scale:TPasLLMGPUBuffer;
begin
 Keys:=ConstantBuffer(aPrefix+'refiner_key',16*2048);
 Values:=ConstantBuffer(aPrefix+'refiner_value',16*2048);
 Scale:=ConstantBuffer(aPrefix+'refiner_scale',1);
 Attend(Keys,Values,fCore,aHead,aStart,16,16,false,true);
 Map(fCore,Scale,fBranch,(fRows-aStart)*2048,2048,5,false,aStart*2048);
end;

// Every layer consumes and updates the residual stream in device memory.
procedure TPasLLMFlashDevice.Tower(const aName:string;const aStart:TPasLLMInt32);
var Prefix,FinalName:string;
    Index,Head,Intermediate,Count,Layers,Physical:TPasLLMInt32;
begin

 // The audio backbone alone uses bidirectional attention and learned memory.
 Count:=fRows*fWidth;
 Layers:=24;
 if fDepth>0 then begin
  Layers:=16+(8*fDepth);
  Intermediate:=6144;
  FinalName:=aName+'norm.weight';
 end else if aStart<0 then begin
  Intermediate:=3584;
  FinalName:=aName+'norm.weight';
 end else begin
  Intermediate:=6144;
  FinalName:=aName+'final_norm.weight';
 end;
 for Index:=0 to Layers-1 do begin

  // Every fourth layer reads all visible keys.
  if fDepth>0 then begin
   fVisit:=IntToStr(Index);
   Physical:=Index;
   if Index>=(Layers-8) then begin
    Physical:=(Index-Layers)+24;
   end else if Index>=8 then begin
    Physical:=8+(Index mod 8);
    if Physical=8 then begin
     Inject(Index=8);
    end;
   end;
   Prefix:=((aName+'layers.')+IntToStr(Physical))+'.';
  end else begin
   Prefix:=((aName+'transformer.layers.')+IntToStr(Index))+'.';
  end;
  RecordPass('flashnorm',[fHidden,ConstantBuffer(Prefix+'input_layernorm.weight',fWidth),fInput],
             ['width'],[fWidth],1,fRows);
  if (Index mod 4)=3 then begin
   Head:=256;
   Attention(Prefix+'self_attn.',aStart<0);
  end else begin
   Head:=128;
   Delta(Prefix+'linear_attn.',(aStart>=0) and odd(Index));
  end;
  if (aStart>=0) and (Index>=18) then begin
   Refine(Prefix,aStart,Head);
  end;
  Map(fBranch,fBranch,fHidden,Count,fWidth,4);

  // The feed-forward gate and its product reuse the previous projections.
  RecordPass('flashnorm',[fHidden,ConstantBuffer(Prefix+'post_attention_layernorm.weight',fWidth),fInput],
             ['width'],[fWidth],1,fRows);
  Project(Prefix+'mlp.gate_proj',fInput,fGate,fRows,fWidth,Intermediate);
  Project(Prefix+'mlp.up_proj',fInput,fRaw,fRows,fWidth,Intermediate);
  Map(fGate,fRaw,fGate,fRows*Intermediate,Intermediate,1);
  Project(Prefix+'mlp.down_proj',fGate,fBranch,fRows,Intermediate,fWidth);
  Map(fBranch,fBranch,fHidden,Count,fWidth,4);

 end;
 RecordPass('flashnorm',[fHidden,ConstantBuffer(FinalName,fWidth),fInput],['width'],[fWidth],1,fRows);
 fGPU.RecordCopy(fInput,fHidden,0,0,Count*4);

end;

// The loop projection and the precomputed decay are shared across repeated layer visits.
procedure TPasLLMFlashDevice.Configure(const aLoop:TPasLLMFlashWeights;const aDepth:TPasLLMInt32;
                                       const aGain,aDecay:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat);
begin
 fDepth:=aDepth;
 fEpsilon:=aEpsilon;
 fContext.Lock.Acquire;
 try
  fGain:=ConstantBuffer('gain',2048,false,pointer(aGain));
  fDecay:=ConstantBuffer('decay',2048,false,pointer(aDecay));
  fLoopProjection:=ConstantBuffer('loop',2048*2048,true,aLoop.DeviceMatrix('projection.weight',2048*2048));
 finally
  fContext.Lock.Release;
 end;
end;

// Position zero invalidates the key cache and resets every recurrent matrix.
procedure TPasLLMFlashDevice.Reset;
begin
 fPosition:=0;
end;

// The prelude writes one anchor per token. Subsequent visits retain its orthogonal complement.
procedure TPasLLMFlashDevice.Inject(const aFirst:boolean);
var Anchor:TPasLLMGPUBuffer;
begin
 Anchor:=Buffer('anchor',fRows*2048);
 if aFirst then begin
  if fRows<=2 then begin
   RecordPass('condvector',[fHidden,fLoopProjection,Anchor],['depth','count','branches','target1'],
              [2048,2048,fRows,2048],512);
  end else begin
   RecordPass('condproject',[fHidden,fLoopProjection,Anchor],['rows','columns','depth','format'],
              [fRows,2048,2048,1],128,(fRows+15) div 16);
  end;
 end;
 RecordPass('flashloop',[fHidden,Anchor,fInitial,fGain,fDecay],['position','first','epsilon'],
            [fPosition,ord(aFirst),PPasLLMUInt32(@fEpsilon)^],fRows);
end;

// The API can request all normalized rows. Song generation needs only the resident last row.
function TPasLLMFlashDevice.Forward(const aIDs:TPasLLMInt32DynamicArray;
                                   const aInitial:TPasLLMFloatDynamicArray;
                                   const aRead:boolean):TPasLLMFloatDynamicArrayDynamicArray;
var Submit:boolean;
    Values:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin

 // The cached positional table grows independently of the prompt block length.
 result:=nil;
 if (fDepth<1) or (length(aIDs)<1) or (length(aIDs)>32) or (fPosition>(24576-length(aIDs))) or
    (length(aInitial)<((fPosition+length(aIDs))*2048)) then begin
  raise ERangeError.Create('Flash context or prompt block exceeded');
 end;
 fContext.Lock.Acquire;
 try
  if (not assigned(fInitial)) or (fInitial.Size<TPasLLMSizeUInt(length(aInitial)*4)) then begin
   fInitial:=Buffer('initial',length(aInitial));
   fContext.WriteBuffer(fInitial,0,pointer(aInitial),length(aInitial)*4);
  end;
  Reserve(length(aIDs),2048);
  Submit:=false;
  fGPU.BeginKernelBatch;
  try
   Embed('model.language_model.embed_tokens.weight',aIDs,FlashVocabulary,2048,fHidden);
   Tower('model.language_model.',-1);
   Submit:=true;
  finally
   Finish(Submit);
  end;
  inc(fPosition,fRows);

  // The direct hidden-state interface returns one separate vector per prompt position.
  if aRead then begin
   Values:=Read(fHidden,fRows*2048);
   SetLength(result,fRows);
   for Index:=0 to fRows-1 do begin
    result[Index]:=copy(Values,Index*2048,2048);
   end;
  end;
 finally
  fContext.Lock.Release;
 end;

end;

// Disjoint tiles retain their best candidates until a single sorted set remains.
function TPasLLMFlashDevice.Draw(const aFirst,aCount,aTopK:TPasLLMInt32;const aAllowEnd:boolean;
                                const aHistory:TPasLLMInt32DynamicArray;
                                const aPenalty,aTemperature,aTopP,aUniform:TPasLLMFloat):TPasLLMInt32;
var Table,Output,History,Current,Next,Temp,Token:TPasLLMGPUBuffer;
    Tile,Count,Groups:TPasLLMInt32;
    Submit:boolean;
begin

 // The tile must shrink the candidate list on every pass.
 if (fPosition=0) or (aFirst<0) or (aCount<aTopK) or (aCount>(FlashVocabulary-aFirst)) or
    (aTopK<1) or (aTopK>1000) then begin
  raise EArgumentException.Create('Invalid Flash vocabulary range');
 end;
 Tile:=512;
 while (Tile<2048) and (aTopK>(Tile div 4)) do begin
  Tile:=Tile*2;
 end;
 fContext.Lock.Acquire;
 try

  // The repeated-token penalty touches at most the recent history window.
  Table:=ConstantBuffer('model.language_model.embed_tokens.weight',FlashVocabulary*2048,true);
  Output:=Buffer('logits',aCount);
  Current:=Buffer('candidates',aCount);
  Next:=Buffer('selected',aCount);
  Token:=Buffer('draw',1);
  History:=Buffer('recent',max(1,length(aHistory)));
  if length(aHistory)>0 then begin
   fContext.WriteBuffer(History,0,pointer(aHistory),length(aHistory)*4);
  end;

  // Projection, selection and sampling share one submission.
  Submit:=false;
  fGPU.BeginKernelBatch;
  try
   fGPU.RecordCopy(fHidden,fInput,(fRows-1)*8192,0,8192);
   RecordPass('condvector',[fInput,Table,Output],['depth','first','count','branches'],
              [2048,aFirst,aCount,1],(aCount+3) div 4);
   if length(aHistory)>0 then begin
    RecordPass('flashpenalty',[Output,History],['base','count','recent','penaltyBits'],
               [aFirst,aCount,length(aHistory),PPasLLMUInt32(@aPenalty)^],1);
   end;
   Count:=aCount;
   repeat
    Groups:=((Count+Tile)-1) div Tile;
    RecordPass('flashtopk',[Output,Current,Next],
               ['count','tile','k','first','base','musicStart','turnEnd','allowEnd'],
               [Count,Tile,aTopK,ord(Count=aCount),aFirst,FlashMusicFirst,FlashEndTurn,ord(aAllowEnd)],Groups);
    Temp:=Current;
    Current:=Next;
    Next:=Temp;
    Count:=((Groups-1)*aTopK)+min(aTopK,Count-((Groups-1)*Tile));
   until Groups=1;
   RecordPass('flashdraw',[Output,Current,Token],['k','base','temperatureBits','massBits','drawBits'],
              [aTopK,aFirst,PPasLLMUInt32(@aTemperature)^,PPasLLMUInt32(@aTopP)^,PPasLLMUInt32(@aUniform)^],1);
   Submit:=true;
  finally
   Finish(Submit);
  end;
  fContext.ReadBuffer(Token,0,@result,4);
  if (result<aFirst) or (result>=(aFirst+aCount)) then begin
   raise EInvalidOp.Create('Invalid Flash sampling distribution');
  end;
 finally
  fContext.Lock.Release;
 end;

end;

end.
