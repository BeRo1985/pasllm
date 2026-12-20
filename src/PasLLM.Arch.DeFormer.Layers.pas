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
unit PasLLM.Arch.DeFormer.Layers;
{$i PasLLM.inc}

// Dense FP32 projections and residual attention share a token-major layout on the CPU and GPU.
// Independent sequences are processed in batches to bound the storage for attention scores.
interface

uses SysUtils,PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.DeFormer.Weights;

// Scratch buffers hold one batch, with the largest one reused for scores and hidden activations.
type { TPasLLMDeFormerLayers }
     TPasLLMDeFormerLayers=class(TPasLLMDeFormerWeights)
      private
       fPool:TPasMP;
       fGPU:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fInput:TPasLLMGPUBuffer;
       fOutput:TPasLLMGPUBuffer;
       fTemp:TPasLLMGPUBuffer;
       fQKV:TPasLLMGPUBuffer;
       fScratch:TPasLLMGPUBuffer;
       fAngles:TPasLLMGPUBuffer;
       // Worker ranges cover complete matrix tiles or heads.
       procedure Parallel(const aData:pointer;const aCount:TPasLLMInt32;const aMethod:TPasMPParallelForMethod);
       // Each tile shares one weight matrix.
       procedure Products(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                          const aFromIndex,aToIndex:TPasMPNativeInt);
       // Independent heads use worker-local score storage.
       procedure Heads(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                       const aFromIndex,aToIndex:TPasMPNativeInt);
       // The host path updates the residual in place.
       procedure TransformerCPU(const aAttention,aMLP:string;const aInput:PPasLLMFloat;
                                const aRows,aWidth,aTokens,aSize:TPasLLMInt32;const aTable:TPasLLMFloatDynamicArray);
       // Temporary buffers grow to the largest batch seen so far.
       procedure Reserve(var aBuffer:TPasLLMGPUBuffer;const aCount:TPasLLMInt32);
       // Cached parameters retain the lifetime of the layer instance.
       function Device(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
       // The addressing mode distinguishes projections and the two attention products.
       procedure Matrix(const aLeft,aRight,aBias,aTarget:TPasLLMGPUBuffer;
                        const aRows,aColumns,aDepth,aHeads,aBatch,aMode:TPasLLMInt32;const aSkip:boolean);
       // The device path retains the residual between branches.
       procedure TransformerGPU(const aAttention,aMLP:string;const aRows,aWidth,aTokens,aSize:TPasLLMInt32);
      public
       // Both execution resources are optional and borrowed.
       constructor Create(const aFileName:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
       // Device allocations belong to this model.
       destructor Destroy; override;
       // The supplied matrices have contiguous rows and disjoint input and output storage.
       procedure Project(const aName:string;const aInput,aOutput:PPasLLMFloat;const aRows,aIn,aOut:TPasLLMInt32;
                         const aBias:boolean=true);
       // Each sequence concatenates all streams for one time step or frequency bin.
       procedure Transform(const aAttention,aMLP:string;var aData:TPasLLMFloatDynamicArray;
                           const aWidth,aStreams,aLength:TPasLLMInt32);
     end;

// The normal distribution function scales each activation in the encoder and feed-forward layers.
procedure DeFormerGELU(var aData:TPasLLMFloatDynamicArray);

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Arch.HTDemucs.Matrix;

// A tile fits the packed CPU matrix kernel and limits the per-worker score allocation.
const TileRows=128;
      BatchRows=16384;
      ScoreBudget=96*1024*1024;

// A projection reads disjoint input rows and shares the same weights across workers.
type TPasLLMDeFormerProduct=record
      Input:PPasLLMFloatArray;
      Output:PPasLLMFloatArray;
      Weight:TPasLLMFloatDynamicArray;
      Bias:TPasLLMFloatDynamicArray;
      Rows:TPasLLMInt32;
      Inputs:TPasLLMInt32;
      Outputs:TPasLLMInt32;
     end;
     PPasLLMDeFormerProduct=^TPasLLMDeFormerProduct;

     // One worker owns all query rows of one head in a sequence.
     TPasLLMDeFormerAttention=record
      QKV:TPasLLMFloatDynamicArray;
      Output:TPasLLMFloatDynamicArray;
      Queries:TPasLLMFloatDynamicArray;
      Keys:TPasLLMFloatDynamicArray;
      Table:TPasLLMFloatDynamicArray;
      Tokens:TPasLLMInt32;
      Width:TPasLLMInt32;
      Size:TPasLLMInt32;
     end;
     PPasLLMDeFormerAttention=^TPasLLMDeFormerAttention;

// A polynomial approximation of the normal tail avoids cancellation for negative inputs.
procedure DeFormerGELU(var aData:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Value:PPasLLMFloat;
    Ratio,Tail:TPasLLMFloat;
begin
 for Index:=0 to length(aData)-1 do begin
  Value:=@aData[Index];
  Ratio:=1.0/(1.0+(TPasLLMFloat(0.23164189)*abs(Value^)));
  Tail:=(TPasLLMFloat(1.061405429)*Ratio)-TPasLLMFloat(1.453152027);
  Tail:=(Tail*Ratio)+TPasLLMFloat(1.421413741);
  Tail:=(Tail*Ratio)-TPasLLMFloat(0.284496736);
  Tail:=(Tail*Ratio)+TPasLLMFloat(0.254829592);
  Tail:=((0.5*Tail)*Ratio)*exp(-0.5*sqr(Value^));
  if Value^<0.0 then begin
   Value^:=Value^*Tail;
  end else begin
   Value^:=Value^*(1.0-Tail);
  end;
 end;
end;

// FIS-RoPE uses the absolute position for the first half and the within-stream position for the second.
function Rotations(const aTokens,aLength,aSize:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Pair,Row,Offset,Position:TPasLLMInt32;
    Exponent,Frequency,Angle:TPasLLMFloat;
begin
 result:=nil;
 SetLength(result,aTokens*aSize);
 for Pair:=0 to (aSize div 2)-1 do begin
  Exponent:=TPasLLMFloat(Pair mod (aSize div 4))/(aSize div 4);
  Frequency:=1.0/TPasLLMFloat(power(10000.0,Exponent));
  for Row:=0 to aTokens-1 do begin
   Position:=Row;
   if Pair>=(aSize div 4) then begin
    Position:=Row mod aLength;
   end;
   Angle:=Position*Frequency;
   Offset:=(Row*aSize)+(Pair*2);
   result[Offset]:=cos(Angle);
   result[Offset+1]:=sin(Angle);
  end;
 end;
end;

// Centering before squaring preserves the variance of nearly constant residual rows.
procedure Normalize(const aInput:PPasLLMFloatArray;var aOutput:TPasLLMFloatDynamicArray;
                    const aWeight,aBias:TPasLLMFloatDynamicArray;const aRows,aWidth:TPasLLMInt32);
var Row,Index,Base:TPasLLMInt32;
    Sum:TPasLLMDouble;
    Mean,Scale:TPasLLMFloat;
begin
 for Row:=0 to aRows-1 do begin

  // The mean and variance refer to a single token.
  Base:=Row*aWidth;
  Sum:=0.0;
  for Index:=0 to aWidth-1 do begin
   Sum:=Sum+aInput^[Base+Index];
  end;
  Mean:=Sum/aWidth;
  Sum:=0.0;
  for Index:=0 to aWidth-1 do begin
   Sum:=Sum+sqr(aInput^[Base+Index]-Mean);
  end;

  // The affine scales and offsets are shared across tokens.
  Scale:=1.0/sqrt((Sum/aWidth)+TPasLLMDouble(1e-5));
  for Index:=0 to aWidth-1 do begin
   aOutput[Base+Index]:=(((aInput^[Base+Index]-Mean)*Scale)*aWeight[Index])+aBias[Index];
  end;

 end;
end;

// The rotary phase acts on adjacent pairs after head-wise RMS normalization.
procedure Rotate(const aRow:PPasLLMFloatArray;const aScale,aTable:TPasLLMFloatDynamicArray;
                 const aPosition,aSize:TPasLLMInt32);
var Index,Column,Offset:TPasLLMInt32;
    Sum,Factor,Left,Right,Cosine,Sine:TPasLLMFloat;
begin

 // Queries and keys have separate learned scales.
 Sum:=0.0;
 for Index:=0 to aSize-1 do begin
  Sum:=Sum+sqr(aRow^[Index]);
 end;
 Factor:=1.0/sqrt((Sum/aSize)+TPasLLMFloat(1e-6));

 // The table already combines both position axes.
 for Index:=0 to (aSize div 2)-1 do begin
  Column:=Index*2;
  Offset:=(aPosition*aSize)+Column;
  Cosine:=aTable[Offset];
  Sine:=aTable[Offset+1];
  Left:=(aRow^[Column]*Factor)*aScale[Column];
  Right:=(aRow^[Column+1]*Factor)*aScale[Column+1];
  aRow^[Column]:=(Left*Cosine)-(Right*Sine);
  aRow^[Column+1]:=(Left*Sine)+(Right*Cosine);
 end;

end;

{ TPasLLMDeFormerLayers }

// The pool and optional device belong to the caller.
constructor TPasLLMDeFormerLayers.Create(const aFileName:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
begin
 inherited Create(aFileName);
 fPool:=aPool;
 fGPU:=aGPU;
 if assigned(fGPU) then begin
  fContext:=fGPU.GPUContext;
 end;
end;

// Cached device weights must retire before the backing arrays.
destructor TPasLLMDeFormerLayers.Destroy;
begin
 if assigned(fContext) then begin
  fContext.ReleaseWeights(self);
 end;
 FreeAndNil(fAngles);
 FreeAndNil(fScratch);
 FreeAndNil(fQKV);
 FreeAndNil(fTemp);
 FreeAndNil(fOutput);
 FreeAndNil(fInput);
 inherited Destroy;
end;

// Identical ranges run synchronously with or without a worker pool.
procedure TPasLLMDeFormerLayers.Parallel(const aData:pointer;const aCount:TPasLLMInt32;
                                        const aMethod:TPasMPParallelForMethod);
begin
 if assigned(fPool) and (aCount>1) then begin
  fPool.Invoke(fPool.ParallelFor(aData,0,aCount-1,aMethod,1,PasMPDefaultDepth,nil,0,0,0,false));
 end else begin
  aMethod(nil,0,aData,0,aCount-1);
 end;
end;

// The bias applies once per completed dot product.
procedure TPasLLMDeFormerLayers.Products(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                        const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMDeFormerProduct;
    Tile,First,Count,Row,Column:TPasLLMInt32;
    Value:PPasLLMFloat;
begin
 Job:=aData;
 for Tile:=aFromIndex to aToIndex do begin
  First:=Tile*TileRows;
  Count:=min(TileRows,Job^.Rows-First);
  HTDemucsMultiply(Count,Job^.Outputs,Job^.Inputs,@Job^.Input^[First*Job^.Inputs],Job^.Inputs,
                   pointer(Job^.Weight),Job^.Inputs,@Job^.Output^[First*Job^.Outputs],Job^.Outputs,false,true);
  if assigned(Job^.Bias) then begin
   for Row:=First to (First+Count)-1 do begin
    for Column:=0 to Job^.Outputs-1 do begin
     Value:=@Job^.Output^[(Row*Job^.Outputs)+Column];
     Value^:=Value^+Job^.Bias[Column];
    end;
   end;
  end;
 end;
end;

// A query tile reads the entire key and value sequence without materializing a full square of scores.
procedure TPasLLMDeFormerLayers.Heads(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                     const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMDeFormerAttention;
    Head,Base,Offset,Row,First,Count,Stride,HeadCount:TPasLLMInt32;
    Temperature:TPasLLMFloat;
    Scores:TPasLLMFloatDynamicArray;
begin

 // The packed QKV matrix interleaves three full channel vectors per row.
 Job:=aData;
 HeadCount:=Job^.Width div Job^.Size;
 Stride:=3*Job^.Width;
 Temperature:=sqrt(TPasLLMFloat(Job^.Size));
 SetLength(Scores,TileRows*Job^.Tokens);

 for Head:=aFromIndex to aToIndex do begin

  // Every stream uses the same head weights at a different phase.
  Base:=(((Head div HeadCount)*Job^.Tokens)*Stride)+((Head mod HeadCount)*Job^.Size);
  for Row:=0 to Job^.Tokens-1 do begin
   Offset:=Base+(Row*Stride);
   Rotate(@Job^.QKV[Offset],Job^.Queries,Job^.Table,Row,Job^.Size);
   Rotate(@Job^.QKV[Offset+Job^.Width],Job^.Keys,Job^.Table,Row,Job^.Size);
  end;

  // A second product applies the normalized probabilities to the unrotated values.
  First:=0;
  while First<Job^.Tokens do begin
   Count:=min(TileRows,Job^.Tokens-First);
   HTDemucsMultiply(Count,Job^.Tokens,Job^.Size,@Job^.QKV[Base+(First*Stride)],Stride,
                    @Job^.QKV[Base+Job^.Width],Stride,pointer(Scores),Job^.Tokens,false,true);
   for Row:=0 to Count-1 do begin
    VocabularySoftMaxWithTemperature(@Scores[Row*Job^.Tokens],Job^.Tokens,Temperature,nil);
   end;
   Offset:=((((Head div HeadCount)*Job^.Tokens)+First)*Job^.Width)+((Head mod HeadCount)*Job^.Size);
   HTDemucsMultiply(Count,Job^.Size,Job^.Tokens,pointer(Scores),Job^.Tokens,
                    @Job^.QKV[Base+(2*Job^.Width)],Stride,@Job^.Output[Offset],Job^.Width,false,false);
   inc(First,Count);
  end;

 end;

end;

// The optional MLP follows frequency attention and each decoder fusion.
procedure TPasLLMDeFormerLayers.TransformerCPU(const aAttention,aMLP:string;const aInput:PPasLLMFloat;
                                              const aRows,aWidth,aTokens,aSize:TPasLLMInt32;
                                              const aTable:TPasLLMFloatDynamicArray);
var Job:TPasLLMDeFormerAttention;
    Temp,Hidden:TPasLLMFloatDynamicArray;
    Count,Index:TPasLLMInt32;
    Value:PPasLLMFloat;
begin

 // The three projections share the normalized input.
 Count:=aRows*aWidth;
 SetLength(Temp,Count);
 Normalize(pointer(aInput),Temp,Tensor(aAttention+'.norm.weight',aWidth),
           Tensor(aAttention+'.norm.bias',aWidth),aRows,aWidth);
 SetLength(Job.QKV,3*Count);
 Project(aAttention+'.attn.qkv',pointer(Temp),pointer(Job.QKV),aRows,aWidth,3*aWidth);

 // All heads write disjoint slices of the concatenated output.
 Job.Tokens:=aTokens;
 Job.Width:=aWidth;
 Job.Size:=aSize;
 Job.Table:=aTable;
 Job.Queries:=Tensor(aAttention+'.attn.q_norm.scale',aSize);
 Job.Keys:=Tensor(aAttention+'.attn.k_norm.scale',aSize);
 SetLength(Job.Output,Count);
 Parallel(@Job,(aRows div aTokens)*(aWidth div aSize),Heads);
 Project(aAttention+'.attn.out',pointer(Job.Output),pointer(Temp),aRows,aWidth,aWidth);
 for Index:=0 to Count-1 do begin
  Value:=@PPasLLMFloatArray(aInput)^[Index];
  Value^:=Value^+Temp[Index];
 end;

 // The feed-forward residual expands to four times the channel count.
 if aMLP<>'' then begin
  Normalize(pointer(aInput),Temp,Tensor(aMLP+'.norm.weight',aWidth),Tensor(aMLP+'.norm.bias',aWidth),aRows,aWidth);
  SetLength(Hidden,4*Count);
  Project(aMLP+'.mlp.0',pointer(Temp),pointer(Hidden),aRows,aWidth,4*aWidth);
  DeFormerGELU(Hidden);
  Project(aMLP+'.mlp.2',pointer(Hidden),pointer(Temp),aRows,4*aWidth,aWidth);
  for Index:=0 to Count-1 do begin
   Value:=@PPasLLMFloatArray(aInput)^[Index];
   Value^:=Value^+Temp[Index];
  end;
 end;

end;

// The device allocation can serve smaller batches on subsequent calls.
procedure TPasLLMDeFormerLayers.Reserve(var aBuffer:TPasLLMGPUBuffer;const aCount:TPasLLMInt32);
begin
 if assigned(aBuffer) and (aBuffer.Size<TPasLLMSizeUInt(aCount*4)) then begin
  FreeAndNil(aBuffer);
 end;
 if not assigned(aBuffer) then begin
  aBuffer:=fContext.AllocateBuffer(aCount*4,TPasLLMGPUBufferUsage.DeviceLocal);
 end;
end;

// Only immutable arrays from the checkpoint enter the device weight cache.
function TPasLLMDeFormerLayers.Device(const aName:string;const aCount:TPasLLMInt32):TPasLLMGPUBuffer;
var Data:TPasLLMFloatDynamicArray;
begin
 Data:=Tensor(aName,aCount);
 result:=fContext.GetWeight(pointer(Data),aCount*4,self);
end;

// Each z slice represents a separate sequence and head for both attention products.
procedure TPasLLMDeFormerLayers.Matrix(const aLeft,aRight,aBias,aTarget:TPasLLMGPUBuffer;
                                       const aRows,aColumns,aDepth,aHeads,aBatch,aMode:TPasLLMInt32;
                                       const aSkip:boolean);
begin
 fGPU.DispatchKernel('deformermatrix',[aLeft,aRight,aBias,fInput,aTarget],
                     ['rows','columns','depth','heads','mode','addSkip'],
                     [aRows,aColumns,aDepth,aHeads,aMode,ord(aSkip)],
                     (aColumns+63) div 64,(aRows+63) div 64,aBatch*aHeads);
end;

// QKV, both attention products and the MLP remain on the device until the residual is complete.
procedure TPasLLMDeFormerLayers.TransformerGPU(const aAttention,aMLP:string;
                                              const aRows,aWidth,aTokens,aSize:TPasLLMInt32);
var HeadCount,Batch,Count,ScoreRows:TPasLLMInt32;
    SwapBuffer:TPasLLMGPUBuffer;

 // Each branch starts from the current residual.
 procedure Norm(const aName:string);
 begin
  fGPU.DispatchKernel('deformernorm',[fInput,Device(aName+'.norm.weight',aWidth),
                                     Device(aName+'.norm.bias',aWidth),fTemp],['width'],[aWidth],aRows);
 end;

 // A completed residual becomes the input to the next branch.
 procedure Residual(const aName:string;const aSource:TPasLLMGPUBuffer;const aDepth:TPasLLMInt32);
 begin
  Matrix(aSource,Device(aName+'.weight',aDepth*aWidth),Device(aName+'.bias',aWidth),fOutput,
         aRows,aWidth,aDepth,1,1,0,true);
  SwapBuffer:=fOutput;
  fOutput:=fInput;
  fInput:=SwapBuffer;
 end;

begin

 // All sequences in one batch have identical lengths and rotary tables.
 HeadCount:=aWidth div aSize;
 Batch:=aRows div aTokens;
 Count:=aRows*aWidth;
 ScoreRows:=aRows*HeadCount;
 Reserve(fTemp,Count);
 Reserve(fOutput,Count);
 Reserve(fQKV,3*Count);
 Reserve(fScratch,max(ScoreRows*aTokens,4*Count));

 // Queries and keys receive their own per-head scales before the two-axis rotation.
 Norm(aAttention);
 Matrix(fTemp,Device(aAttention+'.attn.qkv.weight',(3*aWidth)*aWidth),
        Device(aAttention+'.attn.qkv.bias',3*aWidth),fQKV,aRows,3*aWidth,aWidth,1,1,0,false);
 fGPU.DispatchKernel('deformerrope',[fQKV,Device(aAttention+'.attn.q_norm.scale',aSize),
                                    Device(aAttention+'.attn.k_norm.scale',aSize),fAngles],
                     ['width','size','tokens'],[aWidth,aSize,aTokens],aRows,HeadCount);

 // The score matrix is head-major, while the value product restores token-major rows.
 Matrix(fQKV,fQKV,fInput,fScratch,aTokens,aTokens,aSize,HeadCount,Batch,1,false);
 fGPU.DispatchKernel('condsoftmax',[fScratch,fInput],['rows','keys'],[ScoreRows,aTokens],min(ScoreRows,65535));
 Matrix(fScratch,fQKV,fInput,fTemp,aTokens,aSize,aTokens,HeadCount,Batch,2,false);
 Residual(aAttention+'.attn.out',fTemp,aWidth);

 // GELU transforms the expanded hidden layer in place.
 if aMLP<>'' then begin
  Norm(aMLP);
  Matrix(fTemp,Device(aMLP+'.mlp.0.weight',(4*aWidth)*aWidth),Device(aMLP+'.mlp.0.bias',4*aWidth),
         fScratch,aRows,4*aWidth,aWidth,1,1,0,false);
  fGPU.DispatchKernel('demucselement',[fScratch,fInput,fInput,fInput,fScratch],
                      ['count','bins','frames'],[4*Count,1,1],min(65535,((4*Count)+255) div 256));
  Residual(aMLP+'.mlp.2',fScratch,4*aWidth);
 end;

end;

// The same packed convolution and linear weights supply both projection paths.
procedure TPasLLMDeFormerLayers.Project(const aName:string;const aInput,aOutput:PPasLLMFloat;
                                       const aRows,aIn,aOut:TPasLLMInt32;const aBias:boolean);
var Job:TPasLLMDeFormerProduct;
    Weight,Bias:TPasLLMGPUBuffer;
    First,Count,Mode:TPasLLMInt32;
begin

 // The CPU splits a projection into independent row tiles.
 if not assigned(fGPU) then begin
  Job.Input:=pointer(aInput);
  Job.Output:=pointer(aOutput);
  Job.Weight:=Tensor(aName+'.weight',aIn*aOut);
  if aBias then begin
   Job.Bias:=Tensor(aName+'.bias',aOut);
  end;
  Job.Rows:=aRows;
  Job.Inputs:=aIn;
  Job.Outputs:=aOut;
  Parallel(@Job,((aRows+TileRows)-1) div TileRows,Products);
  exit;
 end;

 // Wide convolution panels use fewer rows per transfer.
 fContext.Lock.Acquire;
 try
  Weight:=Device(aName+'.weight',aIn*aOut);
  if aBias then begin
   Bias:=Device(aName+'.bias',aOut);
   Mode:=0;
  end else begin
   Bias:=Weight;
   Mode:=3;
  end;
  First:=0;
  while First<aRows do begin
   Count:=min(aRows-First,min(BatchRows,(16*1024*1024) div max(aIn,aOut)));
   Reserve(fInput,Count*aIn);
   Reserve(fOutput,Count*aOut);
   fContext.WriteBuffer(fInput,0,@PPasLLMFloatArray(aInput)^[First*aIn],(Count*aIn)*4);
   Matrix(fInput,Weight,Bias,fOutput,Count,aOut,aIn,1,1,Mode,false);
   fContext.ReadBuffer(fOutput,0,@PPasLLMFloatArray(aOutput)^[First*aOut],(Count*aOut)*4);
   inc(First,Count);
  end;
 finally
  fContext.Lock.Release;
 end;

end;

// The paper decoder uses 60-wide heads at widths 240 and 480. All other release widths divide by 64.
procedure TPasLLMDeFormerLayers.Transform(const aAttention,aMLP:string;var aData:TPasLLMFloatDynamicArray;
                                         const aWidth,aStreams,aLength:TPasLLMInt32);
var Size,Tokens,Limit,Count,First,Rows:TPasLLMInt32;
    Table:TPasLLMFloatDynamicArray;
    Data:PPasLLMFloat;
begin

 // The fixed sequence length bounds the score storage and determines the two rotary axes.
 if (aWidth=240) or (aWidth=480) then begin
  Size:=60;
 end else begin
  Size:=64;
 end;
 if (((aWidth<=0) or (aWidth>960)) or ((aWidth mod Size)<>0)) or
    (((aStreams<>2) and (aStreams<>DeFormerSources)) or ((aLength<=0) or (aLength>186))) then begin
  raise EArgumentException.Create('Invalid DeFormer attention dimensions');
 end;
 Tokens:=aStreams*aLength;
 if (length(aData) mod (Tokens*aWidth))<>0 then begin
  raise EArgumentException.Create('Invalid DeFormer attention layout');
 end;
 Rows:=length(aData) div aWidth;
 Limit:=min(BatchRows div Tokens,ScoreBudget div ((aWidth div Size)*sqr(Tokens)))*Tokens;
 Table:=Rotations(Tokens,aLength,Size);

 // Complete sequences share one table, including the last partial batch.
 if assigned(fContext) then begin
  fContext.Lock.Acquire;
 end;
 try
  if assigned(fContext) then begin
   Reserve(fAngles,length(Table));
   fContext.WriteBuffer(fAngles,0,pointer(Table),length(Table)*4);
  end;
  First:=0;
  while First<Rows do begin
   Count:=min(Limit,Rows-First);
   Data:=@aData[First*aWidth];
   if assigned(fContext) then begin
    Reserve(fInput,Count*aWidth);
    fContext.WriteBuffer(fInput,0,Data,(Count*aWidth)*4);
    TransformerGPU(aAttention,aMLP,Count,aWidth,Tokens,Size);
    fContext.ReadBuffer(fInput,0,Data,(Count*aWidth)*4);
   end else begin
    TransformerCPU(aAttention,aMLP,Data,Count,aWidth,Tokens,Size,Table);
   end;
   inc(First,Count);
  end;
 finally
  if assigned(fContext) then begin
   fContext.Lock.Release;
  end;
 end;

end;

end.
