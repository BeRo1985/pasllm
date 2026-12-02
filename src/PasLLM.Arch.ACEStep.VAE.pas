(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Arch.ACEStep.VAE;
{$i PasLLM.inc}

interface

uses SysUtils,PasMP,PasLLM.Types,PasLLM.Arch.ACEStep.VAE.Layers;

// Audio sample rate, frame stride and latent dimensions of the stereo VAE.
const PasLLMVAEAudioRate=48000;
      PasLLMVAELatentChannels=64;
      PasLLMVAESamplesPerFrame=1920;

type TPasLLMVAETrace=procedure(const aName:string;const aChannels,aFrames:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray) of object;
     TPasLLMVAENoise=function(const aName:string;const aChannels,aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray of object;

     // Encodes stereo audio and decodes latent frames in overlapping tiles.
     { TPasLLMACEStepVAE }
     TPasLLMACEStepVAE=class
      private
       fLayers:TPasLLMVAELayers;
       fLock:TPasMPCriticalSection;
       fOnProgress:TPasLLMCountProgress;
       function Network(const aInput:TPasLLMVAEPlane;const aEncode:boolean;const aTrace:TPasLLMVAETrace):TPasLLMVAEPlane;
       function Process(const aInput:TPasLLMFloatDynamicArray;const aEncode:boolean;const aChunk,aOverlap:TPasLLMInt32;
                        const aSeed:TPasLLMUInt64;const aNoise:TPasLLMVAENoise;const aTrace:TPasLLMVAETrace):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aFileName:string;const aPool:TPasMP=nil;
                          const aPrecision:TPasLLMVAEPrecision=TPasLLMVAEPrecision.Checkpoint); overload;
       // Takes ownership of the execution layers.
       constructor Create(const aLayers:TPasLLMVAELayers); overload;
       destructor Destroy; override;
       function Encode(const aAudio:TPasLLMFloatDynamicArray;const aSeed:TPasLLMUInt64=1;
                       const aChunkSamples:TPasLLMInt32=1440000;const aOverlapSamples:TPasLLMInt32=96000;
                       const aNoise:TPasLLMVAENoise=nil;const aTrace:TPasLLMVAETrace=nil):TPasLLMFloatDynamicArray;
       function Decode(const aLatents:TPasLLMFloatDynamicArray;const aChunkFrames:TPasLLMInt32=512;
                       const aOverlapFrames:TPasLLMInt32=64;const aTrace:TPasLLMVAETrace=nil):TPasLLMFloatDynamicArray;
       property OnProgress:TPasLLMCountProgress read fOnProgress write fOnProgress;
     end;

function PasLLMNextUniform(var aState:TPasLLMUInt64):TPasLLMDouble;
procedure PasLLMFillNormalNoise(var aValues:TPasLLMFloatDynamicArray;var aState:TPasLLMUInt64);

implementation

uses Math,PasLLM.SafeTensors;

{ TPasLLMACEStepVAE }

constructor TPasLLMACEStepVAE.Create(const aFileName:string;const aPool:TPasMP;const aPrecision:TPasLLMVAEPrecision);
begin
 inherited Create;
 fLayers:=TPasLLMVAELayers.Create(aFileName,aPrecision,aPool);
 fLock:=TPasMPCriticalSection.Create;
end;

constructor TPasLLMACEStepVAE.Create(const aLayers:TPasLLMVAELayers);
begin
 inherited Create;
 if not assigned(aLayers) then begin
  raise EArgumentException.Create('Missing VAE execution layers');
 end;
 fLayers:=aLayers;
 fLock:=TPasMPCriticalSection.Create;
end;

destructor TPasLLMACEStepVAE.Destroy;
begin
 FreeAndNil(fLayers);
 FreeAndNil(fLock);
 inherited Destroy;
end;

// Run the residual and resampling stages of the VAE in model order.
function TPasLLMACEStepVAE.Network(const aInput:TPasLLMVAEPlane;const aEncode:boolean;const aTrace:TPasLLMVAETrace):TPasLLMVAEPlane;
// Stage strides, channel widths and residual dilations of the VAE.
const StageCount=5;
      Strides:array[0..StageCount-1] of TPasLLMInt32=
       (
        2,
        4,
        4,
        6,
        10
       );
      WidthCount=6;
      Widths:array[0..WidthCount-1] of TPasLLMInt32=
       (
        128,
        128,
        256,
        512,
        1024,
        2048
       );
      DilationCount=3;
      Dilations:array[0..DilationCount-1] of TPasLLMInt32=
       (
        1,
        3,
        9
       );
var Value,Skip:TPasLLMVAEPlane;
    Part,Block,UnitName:string;
    Index,Stage,UnitIndex,Stride,Width:TPasLLMInt32;
    Detailed:boolean;

 procedure Trace(const aName:string;const aEnabled:boolean=true);
 begin
  fLayers.Keep(Value.Data.Device,Skip.Data.Device);
  if aEnabled and assigned(aTrace) then begin
   aTrace('vae.'+aName,Value.Channels,Value.Frames,Value.Data.Expand);
  end;
 end;

begin

 Skip:=Default(TPasLLMVAEPlane);

 // Both directions use the same residual units, with the resampling on opposite sides.
 if aEncode then begin
  Part:='encoder';
  Width:=Widths[0];
 end else begin
  Part:='decoder';
  Width:=Widths[5];
 end;

 // Run the input convolution before entering the residual stages.
 fLayers.SelectStage(-1,length(Strides));
 Value:=fLayers.Conv(Part+'.conv1',aInput,Width,7,1,1);

 Trace(Part+'.conv1');

 // Place stages in execution order in both the encoder and decoder.
 for Index:=0 to 4 do begin

  fLayers.SelectStage(Index,length(Strides));
  Stage:=Index;

  if not aEncode then begin
   Stage:=4-Index;
  end;

  Stride:=Strides[Stage];
  Detailed:=Stage=4;
  Block:=(Part+'.block.')+IntToStr(Index);

  if not aEncode then begin
   Value:=fLayers.Snake(Block+'.snake1',Value);

   Trace(Block+'.snake1',Detailed);
   Value:=fLayers.Conv(Block+'.conv_t1',Value,Widths[Stage],2*Stride,Stride,1,true);

   Trace(Block+'.conv_t1',Detailed);
  end;

  // Keep the skip in its original precision until the residual sum.
  for UnitIndex:=0 to 2 do begin
   UnitName:=(Block+'.res_unit')+IntToStr(UnitIndex+1);
   Skip:=Value;
   Value:=fLayers.Snake(UnitName+'.snake1',Value);
   fLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=fLayers.Conv(UnitName+'.conv1',Value,Skip.Channels,7,1,Dilations[UnitIndex]);
   fLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=fLayers.Snake(UnitName+'.snake2',Value);
   fLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=fLayers.Conv(UnitName+'.conv2',Value,Skip.Channels,1,1,1);
   fLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=fLayers.Add(UnitName,Value,Skip);
   Skip:=Default(TPasLLMVAEPlane);

   Trace(UnitName,Detailed);
  end;

  if aEncode then begin
   Value:=fLayers.Snake(Block+'.snake1',Value);

   Trace(Block+'.snake1',Detailed);
   Value:=fLayers.Conv(Block+'.conv1',Value,Widths[Stage+1],2*Stride,Stride,1);

   Trace(Block+'.conv1',Detailed);
  end;

  Trace(Block);

 end;

 // The encoder emits both posterior parameters. The final decoder filter has no bias.
 fLayers.SelectStage(-1,length(Strides));
 Value:=fLayers.Snake(Part+'.snake1',Value);

 Trace(Part+'.snake1');

 if aEncode then begin
  Width:=2*PasLLMVAELatentChannels;
  Value:=fLayers.Conv(Part+'.conv2',Value,Width,3,1,1);
 end else begin
  Value:=fLayers.Conv(Part+'.conv2',Value,2,7,1,1);
 end;

 Trace(Part+'.conv2');
 result:=Value;

end;

// An open uniform interval keeps the Box-Muller logarithm finite at either endpoint.
function PasLLMNextUniform(var aState:TPasLLMUInt64):TPasLLMDouble;
var Bits:TPasLLMUInt32;
begin
 if aState=0 then begin
  aState:=$9e3779b9;
 end;

 aState:=aState xor (aState shr 12);
 aState:=aState xor (aState shl 25);
 aState:=aState xor (aState shr 27);
 Bits:=(aState*TPasLLMUInt64($2545f4914f6cdd1d)) shr 32;
 result:=(TPasLLMDouble(Bits)+0.5)/4294967296.0;
end;

// Fill the tensor with seeded normally distributed samples.
procedure PasLLMFillNormalNoise(var aValues:TPasLLMFloatDynamicArray;var aState:TPasLLMUInt64);
// A full turn in radians.
const TwoPi:TPasLLMDouble=6.2831853071795864769;
var Index:TPasLLMSizeInt;
    Radius,Angle:TPasLLMDouble;
begin

 // The xorshift generator requires a nonzero state.
 if aState=0 then begin
  aState:=$9e3779b9;
 end;

 // Generate independent Gaussian pairs for posterior sampling and diffusion.
 Index:=0;

 while Index<length(aValues) do begin

  Radius:=sqrt((-2.0)*ln(PasLLMNextUniform(aState)));
  Angle:=TwoPi*PasLLMNextUniform(aState);
  aValues[Index]:=Radius*cos(Angle);
  inc(Index);

  if Index<length(aValues) then begin
   aValues[Index]:=Radius*sin(Angle);
   inc(Index);
  end;

 end;

end;

// Process the signal in overlapping tiles and assemble the output frames.
function TPasLLMACEStepVAE.Process(const aInput:TPasLLMFloatDynamicArray;const aEncode:boolean;const aChunk,aOverlap:TPasLLMInt32;
                                   const aSeed:TPasLLMUInt64;const aNoise:TPasLLMVAENoise;
                                   const aTrace:TPasLLMVAETrace):TPasLLMFloatDynamicArray;
// Numerical floor used by this layer.
const Epsilon:TPasLLMFloat=1e-4;
var Channels,Outputs,Frames,Overlap,Stride,Tile,CoreStart,CoreEnd,Start,Stop,Window,Index,Count,Channel:TPasLLMInt32;
    TrimStart,TrimEnd,CoreLength,Capacity,Written,NewCapacity:TPasLLMInt32;
    State:TPasLLMUInt64;
    Scale:TPasLLMFloat;
    Factor:TPasLLMDouble;
    Plane:TPasLLMVAEPlane;
    Input,Values,Mean,Std,Noise,Sample,Stitched,Resized:TPasLLMFloatDynamicArray;
    Prefix:string;
    Tiled:boolean;
    LayerTrace:TPasLLMVAETrace;

 procedure RoundPosterior(var aValues:TPasLLMFloatDynamicArray);
 var Storage:TPasLLMVAEStorage;
 begin
  if fLayers.Format<>TPasLLMSafeTensorsDataType.F32 then begin
   Storage.Store(aValues,fLayers.Format);
   aValues:=Storage.Expand;
  end;
 end;

 procedure Emit(const aName:string;const aData:TPasLLMFloatDynamicArray;const aChannels:TPasLLMInt32);
 begin
  if assigned(aTrace) then begin
   aTrace(aName,aChannels,length(aData) div aChannels,aData);
  end;
 end;

begin

 // Derive the core and halo geometry in the units of the input.
 Channels:=PasLLMVAELatentChannels;
 Outputs:=2;

 if aEncode then begin
  Channels:=2;
  Outputs:=PasLLMVAELatentChannels;
 end;

 Frames:=VAEFrameCount(length(aInput),Channels);

 if (aChunk<1) or (aOverlap<0) then begin
  raise EArgumentException.Create('Invalid VAE tile dimensions');
 end;

 if aEncode and (Frames<PasLLMVAESamplesPerFrame) then begin
  raise EArgumentException.Create('VAE encode requires at least 1920 samples per channel');
 end;

 if (not aEncode) and (Frames>(High(TPasLLMInt32) div PasLLMVAESamplesPerFrame)) then begin
  raise EArgumentException.Create('Decoded audio exceeds the supported frame count');
 end;

 // Select the overlap used to trim neighbouring tiles.
 Overlap:=aOverlap;

 if not aEncode then begin
  while ((TPasLLMInt64(Overlap)*2)>=aChunk) and (Overlap>4) do begin
   Overlap:=max(4,Overlap div 2);
  end;
 end;

 // Decide whether the entire sequence fits in one tile.
 Tiled:=Frames>aChunk;
 Stride:=Frames;

 if Tiled then begin
  if (TPasLLMInt64(Overlap)*2)>=aChunk then begin
   raise EArgumentException.Create('VAE tile must have a nonempty core');
  end;

  Stride:=aChunk-(2*Overlap);
 end;

 if aEncode then begin
  Emit('audio',aInput,Channels);
 end else begin
  Emit('latents',aInput,Channels);
 end;

 // Initialize the tile counter and output bookkeeping.
 Tile:=0;
 Written:=0;
 Capacity:=0;
 Factor:=0.0;
 State:=aSeed;

 // Advance through the sequence one retained core at a time.
 CoreStart:=0;

 while CoreStart<Frames do begin

  CoreEnd:=CoreStart+min(Frames-CoreStart,Stride);
  Start:=max(0,CoreStart-Overlap);
  Stop:=CoreEnd+min(Frames-CoreEnd,Overlap);
  Window:=Stop-Start;
  Prefix:='';
  LayerTrace:=aTrace;

  if Tiled then begin
   Prefix:=('tile.'+IntToStr(Tile))+'.';
   LayerTrace:=nil;
  end;

  SetLength(Input,TPasLLMSizeInt(Channels)*Window);

  for Channel:=0 to Channels-1 do begin
   Move(aInput[(TPasLLMSizeInt(Channel)*Frames)+Start],Input[TPasLLMSizeInt(Channel)*Window],Window*SizeOf(TPasLLMFloat));
  end;

  // Run the network on the assembled input tile.
  try
   Plane:=Network(fLayers.Plane(Input,Channels),aEncode,LayerTrace);
   Values:=Plane.Data.Expand;
  finally
   fLayers.Keep(nil,nil);
  end;

  // Sample each independent posterior before trimming its context.
  if aEncode then begin

   Count:=Outputs*Plane.Frames;
   Mean:=copy(Values,0,Count);
   SetLength(Std,Count);

   for Index:=0 to Count-1 do begin

    Scale:=Values[Count+Index];

    if Scale>20.0 then begin
     Std[Index]:=Scale;
    end else begin
     Std[Index]:=lnxp1(exp(TPasLLMDouble(Scale)));
    end;

   end;

   RoundPosterior(Std);

   for Index:=0 to Count-1 do begin
    Std[Index]:=Std[Index]+Epsilon;
   end;

   RoundPosterior(Std);

   if not Tiled then begin
    Emit('posterior.mean',Mean,Outputs);
    Emit('posterior.std',Std,Outputs);
   end;

   if assigned(aNoise) then begin
    Noise:=aNoise(Prefix+'posterior.noise',Outputs,Plane.Frames);

    if length(Noise)<>Count then begin
     raise EArgumentException.Create('Invalid posterior noise length');
    end;
   end else begin
    SetLength(Noise,Count);
    PasLLMFillNormalNoise(Noise,State);
   end;

   RoundPosterior(Noise);

   Emit(Prefix+'posterior.noise',Noise,Outputs);
   SetLength(Sample,Count);

   for Index:=0 to Count-1 do begin
    Sample[Index]:=Std[Index]*Noise[Index];
   end;

   RoundPosterior(Sample);

   for Index:=0 to Count-1 do begin
    Sample[Index]:=Mean[Index]+Sample[Index];
   end;

   Plane:=fLayers.Plane(Sample,Outputs);
   Values:=Plane.Data.Expand;

   Emit(Prefix+'latent',Values,Outputs);

  end else if Tiled then begin
   Emit(Prefix+'audio',Values,Outputs);
  end;

  if assigned(fOnProgress) then begin
   fOnProgress(Tile+1,((Frames-1) div Stride)+1);
  end;

  if not Tiled then begin
   Stitched:=Values;
   Written:=Plane.Frames;
   Capacity:=Written;
   break;
  end;

  // Use the first window's observed ratio for all later trims, including a partial last window.
  if Tile=0 then begin
   Factor:=TPasLLMDouble(Plane.Frames)/Window;
   Capacity:=round(Frames*Factor);
   SetLength(Stitched,TPasLLMSizeInt(Outputs)*Capacity);
  end;

  TrimStart:=round((CoreStart-Start)*Factor);
  TrimEnd:=round((Stop-CoreEnd)*Factor);
  CoreLength:=max(0,(Plane.Frames-TrimStart)-TrimEnd);

  if (Capacity-Written)<CoreLength then begin

   // A nonaligned custom window can round to a different length from the first window's estimate.
   NewCapacity:=Written+CoreLength;
   SetLength(Resized,TPasLLMSizeInt(Outputs)*NewCapacity);

   for Channel:=0 to Outputs-1 do begin
    Move(Stitched[TPasLLMSizeInt(Channel)*Capacity],Resized[TPasLLMSizeInt(Channel)*NewCapacity],Written*SizeOf(TPasLLMFloat));
   end;

   Stitched:=Resized;
   Resized:=nil;
   Capacity:=NewCapacity;

  end;

  // Copy the retained core of each output channel into its destination.
  for Channel:=0 to Outputs-1 do begin
   if CoreLength>0 then begin
    Move(Values[(TPasLLMSizeInt(Channel)*Plane.Frames)+TrimStart],
         Stitched[(TPasLLMSizeInt(Channel)*Capacity)+Written],CoreLength*SizeOf(TPasLLMFloat));
   end;
  end;

  inc(Written,CoreLength);
  inc(Tile);
  CoreStart:=CoreEnd;

 end;

 // Trim the stitched buffer to the number of frames actually written.
 if Written<>Capacity then begin
  for Channel:=1 to Outputs-1 do begin
   Move(Stitched[TPasLLMSizeInt(Channel)*Capacity],Stitched[TPasLLMSizeInt(Channel)*Written],Written*SizeOf(TPasLLMFloat));
  end;

  SetLength(Stitched,TPasLLMSizeInt(Outputs)*Written);
 end;

 if aEncode then begin
  Emit('latents',Stitched,Outputs);
 end else begin
  Emit('audio',Stitched,Outputs);
 end;

 result:=Stitched;

end;

function TPasLLMACEStepVAE.Encode(const aAudio:TPasLLMFloatDynamicArray;const aSeed:TPasLLMUInt64;const aChunkSamples,aOverlapSamples:TPasLLMInt32;
                                  const aNoise:TPasLLMVAENoise;const aTrace:TPasLLMVAETrace):TPasLLMFloatDynamicArray;
begin
 fLock.Acquire;
 try
  result:=Process(aAudio,true,aChunkSamples,aOverlapSamples,aSeed,aNoise,aTrace);
 finally
  fLock.Release;
 end;
end;

function TPasLLMACEStepVAE.Decode(const aLatents:TPasLLMFloatDynamicArray;const aChunkFrames,aOverlapFrames:TPasLLMInt32;
                                  const aTrace:TPasLLMVAETrace):TPasLLMFloatDynamicArray;
begin
 fLock.Acquire;
 try
  result:=Process(aLatents,false,aChunkFrames,aOverlapFrames,0,nil,aTrace);
 finally
  fLock.Release;
 end;
end;

end.
