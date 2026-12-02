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
unit PasLLM.Arch.HTDemucs;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Arch.HTDemucs.Layers;

// Sample rate and output dimensions of the separator.
const HTDemucsSampleRate=44100;
      HTDemucsStemCount=4;
      HTDemucsMaxShift=HTDemucsSampleRate div 2;

type TPasLLMHTDemucsShifts=array[0..HTDemucsStemCount-1] of TPasLLMInt32;
     TPasLLMHTDemucsNames=array[0..HTDemucsStemCount-1] of string;
     TPasLLMHTDemucsBagWeights=array[0..HTDemucsStemCount-1,0..HTDemucsStemCount-1] of TPasLLMFloat;
     TPasLLMHTDemucsTrace=procedure(const aName:string;const aShape:array of TPasLLMInt64;
                                    const aData:TPasLLMFloatDynamicArray) of object;

     // Separates stereo audio into stems using the configured model ensemble.
     { TPasLLMHTDemucs }
     TPasLLMHTDemucs=class
      private
       fDirectory:string;
       fModels:TPasLLMHTDemucsNames;
       fBagWeights:TPasLLMHTDemucsBagWeights;
       procedure ReadBag;
      protected
       function CreateLayers(const aFileName:string;const aMember:TPasLLMInt32):TPasLLMDemucsLayers; virtual;
       function Segment(const aLayers:TPasLLMDemucsLayers;const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;
                        const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean):TPasLLMFloatDynamicArray; virtual;
      public
       constructor Create(const aModelDirectory:string);
       destructor Destroy; override;
       // Input is planar stereo at 44100 Hz. Output is [drums, bass, other, vocals] x stereo x samples.
       function Separate(const aAudio:TPasLLMFloatDynamicArray;const aSeed:TPasLLMUInt32=1):TPasLLMFloatDynamicArray; overload;
       function Separate(const aAudio:TPasLLMFloatDynamicArray;const aShifts:TPasLLMHTDemucsShifts;
                         const aTrace:TPasLLMHTDemucsTrace=nil):TPasLLMFloatDynamicArray; overload;
     end;

procedure HTDemucsAddPositions(var aTensor:TPasLLMDemucsTensor;const aBins:TPasLLMSizeInt;const aSpectral:boolean);

implementation

uses Classes,Math,PasLLM.Arch.HTDemucs.Spectrum;

// Window size in samples for overlapping separation.
const SegmentLength=(HTDemucsSampleRate*39) div 5;
      SegmentStride=(SegmentLength*3) div 4;
      SpectralEpsilon:TPasLLMFloat=1e-5;
      AudioEpsilon:TPasLLMFloat=1e-8;

{ TPasLLMHTDemucs }

constructor TPasLLMHTDemucs.Create(const aModelDirectory:string);
begin
 inherited Create;
 fDirectory:=IncludeTrailingPathDelimiter(aModelDirectory);
 ReadBag;
end;

destructor TPasLLMHTDemucs.Destroy;
begin
 inherited Destroy;
end;

// Keep one ensemble member's weights alive across all of its overlapping segments.
function TPasLLMHTDemucs.CreateLayers(const aFileName:string;const aMember:TPasLLMInt32):TPasLLMDemucsLayers;
begin
 result:=TPasLLMDemucsLayers.Create(aFileName);
end;

// Read the model names and per-source weights from the FT release's YAML flow sequences.
procedure TPasLLMHTDemucs.ReadBag;
var Lines:TStringList;
    Source,Token:string;
    Position,Start,Model,Stem:TPasLLMSizeInt;
    Code:TPasLLMInt32;
    Total:TPasLLMDouble;
    Value:TPasLLMFloat;

 procedure SkipSpace;
 begin
  while (Position<=length(Source)) and (Source[Position]<=' ') do begin
   inc(Position);
  end;
 end;

 procedure Expect(const aText:string);
 begin
  SkipSpace;
  if copy(Source,Position,length(aText))<>aText then begin
   raise EArgumentException.Create('Invalid HTDemucs-ft bag near '+copy(Source,Position,32));
  end;
  inc(Position,length(aText));
 end;

begin

 Lines:=TStringList.Create;

 try
  Lines.LoadFromFile(fDirectory+'htdemucs_ft.yaml');
  Source:=Lines.Text;
 finally
  FreeAndNil(Lines);
 end;

 // Read the ordered checkpoint signatures from the bag.
 Position:=1;
 Expect('models:');
 Expect('[');

 for Model:=0 to HTDemucsStemCount-1 do begin

  if Model>0 then begin
   Expect(',');
  end;

  Expect('''');
  Start:=Position;

  while (Position<=length(Source)) and CharInSet(Source[Position],['0'..'9','a'..'f']) do begin
   inc(Position);
  end;

  fModels[Model]:=copy(Source,Start,Position-Start);

  if length(fModels[Model])<>8 then begin
   raise EArgumentException.Create('Expected an eight-digit HTDemucs model signature');
  end;

  Expect('''');

 end;

 Expect(']');

 // Parse one weight for each model and output stem.
 Expect('weights:');
 Expect('[');

 for Model:=0 to HTDemucsStemCount-1 do begin

  Expect('[');

  for Stem:=0 to HTDemucsStemCount-1 do begin

   SkipSpace;
   Start:=Position;

   while (Position<=length(Source)) and CharInSet(Source[Position],['0'..'9','.','e','E','+','-']) do begin
    inc(Position);
   end;

   Token:=copy(Source,Start,Position-Start);
   Val(Token,Value,Code);

   if (((Code<>0) or (Value<0.0)) or IsInfinite(Value)) or IsNan(Value) then begin
    raise EArgumentException.Create('Invalid HTDemucs source weight '+Token);
   end;

   fBagWeights[Model,Stem]:=Value;

   if Stem<(HTDemucsStemCount-1) then begin
    Expect(',');
   end;

  end;

  Expect(']');
  SkipSpace;

  if (Position<=length(Source)) and (Source[Position]=',') then begin
   inc(Position);
  end;

 end;

 Expect(']');

 // Each output stem needs a positive total weight for normalization.
 for Stem:=0 to HTDemucsStemCount-1 do begin

  Total:=0.0;

  for Model:=0 to HTDemucsStemCount-1 do begin
   Total:=Total+fBagWeights[Model,Stem];
  end;

  if Total<=0.0 then begin
   raise EArgumentException.Create('Missing HTDemucs source weight');
  end;

 end;

end;

// Encode the complex channel planes as a contiguous real view with a final axis of two.
function ComplexView(const aTensor:TPasLLMDemucsTensor):TPasLLMFloatDynamicArray;
var Channel,Index,Plane,Offset:TPasLLMSizeInt;
begin

 result:=nil;
 Plane:=aTensor.Bins*aTensor.Frames;
 SetLength(result,length(aTensor.Data));

 for Channel:=0 to (aTensor.Channels div 2)-1 do begin

  Offset:=(Channel*2)*Plane;

  for Index:=0 to Plane-1 do begin
   result[Offset+(Index*2)]:=aTensor.Data[Offset+Index];
   result[(Offset+(Index*2))+1]:=aTensor.Data[(Offset+Plane)+Index];
  end;

 end;

end;

// The transformer flattens frame first and frequency second.
function Tokens(const aTensor:TPasLLMDemucsTensor):TPasLLMDemucsTensor;
var Channel,Frame,Bin,Start:TPasLLMSizeInt;
begin

 result:=HTDemucsTensor(aTensor.Channels,1,aTensor.Frames*aTensor.Bins);

 for Channel:=0 to aTensor.Channels-1 do begin

  Start:=Channel*result.Frames;

  for Frame:=0 to aTensor.Frames-1 do begin
   for Bin:=0 to aTensor.Bins-1 do begin
    result.Data[(Start+(Frame*aTensor.Bins))+Bin]:=aTensor.Data[(Start+(Bin*aTensor.Frames))+Frame];
   end;
  end;

 end;

end;

// Reshape frequency features into the grid of bins and time frames.
function FrequencyGrid(const aTensor:TPasLLMDemucsTensor;const aBins:TPasLLMSizeInt):TPasLLMDemucsTensor;
var Channel,Frame,Bin,Start:TPasLLMSizeInt;
begin

 result:=HTDemucsTensor(aTensor.Channels,aBins,aTensor.Frames div aBins);

 for Channel:=0 to result.Channels-1 do begin

  Start:=Channel*aTensor.Frames;

  for Frame:=0 to result.Frames-1 do begin
   for Bin:=0 to aBins-1 do begin
    result.Data[(Start+(Bin*result.Frames))+Frame]:=aTensor.Data[(Start+(Frame*aBins))+Bin];
   end;
  end;

 end;

end;

// Add sinusoidal position information to the transformer features.
procedure HTDemucsAddPositions(var aTensor:TPasLLMDemucsTensor;const aBins:TPasLLMSizeInt;const aSpectral:boolean);
var Channel,Token,Half,Index,Coordinate:TPasLLMSizeInt;
    Factor,Phase,Value,Exponent:TPasLLMFloat;
    UseCosine:boolean;
begin

 Half:=aTensor.Channels div 2;

 for Channel:=0 to aTensor.Channels-1 do begin

  if aSpectral then begin
   Index:=(Channel mod Half) and (not 1);
   Exponent:=Index*TPasLLMFloat((-ln(10000.0))/Half);
   Factor:=exp(Exponent);
   UseCosine:=odd(Channel);
  end else begin
   Exponent:=TPasLLMFloat(Channel mod Half)/(Half-1);
   Factor:=Power(10000.0,Exponent);
   UseCosine:=Channel<Half;
  end;

  // Apply the positional component along the token axis.
  for Token:=0 to aTensor.Frames-1 do begin

   if aSpectral then begin
    if Channel<Half then begin
     Coordinate:=Token div aBins;
    end else begin
     Coordinate:=Token mod aBins;
    end;

    Phase:=Coordinate*Factor;
   end else begin
    Phase:=Token/Factor;
   end;

   if UseCosine then begin
    Value:=cos(Phase);
   end else begin
    Value:=sin(Phase);
   end;

   Index:=(Channel*aTensor.Frames)+Token;
   aTensor.Data[Index]:=aTensor.Data[Index]+Value;

  end;

 end;

end;

procedure Normalize(var aTensor:TPasLLMDemucsTensor;out aMean,aStd:TPasLLMFloat);
var Index:TPasLLMSizeInt;
    Divisor:TPasLLMFloat;
begin
 HTDemucsMoments(aTensor.Data,aMean,aStd);
 Divisor:=aStd+SpectralEpsilon;
 for Index:=0 to length(aTensor.Data)-1 do begin
  aTensor.Data[Index]:=(aTensor.Data[Index]-aMean)/Divisor;
 end;
end;

// Separate a single overlapping window of the input audio.
function TPasLLMHTDemucs.Segment(const aLayers:TPasLLMDemucsLayers;const aAudio:TPasLLMFloatDynamicArray;const aPrefix:string;
                                 const aTrace:TPasLLMHTDemucsTrace;const aDetailed:boolean):TPasLLMFloatDynamicArray;
var Spectrum,Wave,Previous,Pre:TPasLLMDemucsTensor;
    Saved,SavedWave:array[0..3] of TPasLLMDemucsTensor;
    Lengths:array[0..3] of TPasLLMSizeInt;
    Embedding:TPasLLMDemucsWeight;
    Layer,Index,Bin,Channel,Frame,Start,Bins,Frames:TPasLLMSizeInt;
    Mean,Std,WaveMean,WaveStd,Value:TPasLLMFloat;
    Prefix:string;
    Detailed:boolean;

 procedure Trace(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
 begin
  if Detailed then begin
   aTrace(aPrefix+aName,aShape,aData);
  end;
 end;

 procedure TraceGrid(const aName:string;const aTensor:TPasLLMDemucsTensor);
 begin
  if aTensor.Bins=1 then begin
   Trace(aName,[1,aTensor.Channels,aTensor.Frames],aTensor.Data);
  end else begin
   Trace(aName,[1,aTensor.Channels,aTensor.Bins,aTensor.Frames],aTensor.Data);
  end;
 end;

 // Expose the features in token order to the trace callback.
 procedure TraceTokens(const aName:string;const aTensor:TPasLLMDemucsTensor);
 var Data:TPasLLMFloatDynamicArray;
     Token,Feature:TPasLLMSizeInt;
 begin

  if Detailed then begin

   SetLength(Data,length(aTensor.Data));

   for Token:=0 to aTensor.Frames-1 do begin
    for Feature:=0 to aTensor.Channels-1 do begin
     Data[(Token*aTensor.Channels)+Feature]:=aTensor.Data[(Feature*aTensor.Frames)+Token];
    end;
   end;

   Trace(aName,[1,aTensor.Frames,aTensor.Channels],Data);

  end;

 end;

begin

 Detailed:=aDetailed and assigned(aTrace);

 if assigned(aTrace) then begin
  aTrace(aPrefix+'input',[1,2,SegmentLength],aAudio);
 end;

 // Pack the stereo complex spectrum into four real channels.
 Spectrum.Channels:=4;
 Spectrum.Bins:=HTDemucsBins;
 Frames:=((SegmentLength+HTDemucsHop)-1) div HTDemucsHop;
 Spectrum.Frames:=Frames;
 Spectrum.Data:=HTDemucsSpectrum(aAudio,2,SegmentLength);

 if Detailed then begin
  Trace('spec',[1,2,HTDemucsBins,Frames,2],ComplexView(Spectrum));
 end;

 TraceGrid('magnitude',Spectrum);
 Normalize(Spectrum,Mean,Std);
 Wave.Channels:=2;
 Wave.Bins:=1;
 Wave.Frames:=SegmentLength;
 Wave.Data:=copy(aAudio);
 Normalize(Wave,WaveMean,WaveStd);
 TraceGrid('encoder.0.input',Spectrum);
 TraceGrid('tencoder.0.input',Wave);

 // Preserve each encoder output for the corresponding decoder skip connection.
 for Layer:=0 to 3 do begin

  Lengths[Layer]:=Wave.Frames;
  Wave:=aLayers.Encode(Wave,'tencoder.'+IntToStr(Layer),false);
  Spectrum:=aLayers.Encode(Spectrum,'encoder.'+IntToStr(Layer),true);
  TraceGrid('tencoder.'+IntToStr(Layer),Wave);
  TraceGrid('encoder.'+IntToStr(Layer),Spectrum);

  if Layer=0 then begin

   Embedding:=aLayers.Weight('freq_emb.embedding.weight');

   if length(Embedding.Data)<>(Spectrum.Bins*Spectrum.Channels) then begin
    raise EArgumentException.Create('Incompatible frequency embedding');
   end;

   // Add the trained frequency embedding to each spectral channel.
   for Channel:=0 to Spectrum.Channels-1 do begin
    for Bin:=0 to Spectrum.Bins-1 do begin

     Value:=(Embedding.Data[(Bin*Spectrum.Channels)+Channel]*10.0)*TPasLLMFloat(0.2);
     Start:=((Channel*Spectrum.Bins)+Bin)*Frames;

     for Frame:=Start to (Start+Frames)-1 do begin
      Spectrum.Data[Frame]:=Spectrum.Data[Frame]+Value;
     end;

    end;
   end;

   TraceGrid('encoder.1.input',Spectrum);

  end;

  Saved[Layer]:=Spectrum;
  SavedWave[Layer]:=Wave;

 end;

 // Both cross-attention directions read the outputs from the previous layer.
 Spectrum:=aLayers.Linear(Spectrum,'channel_upsampler');
 Wave:=aLayers.Linear(Wave,'channel_upsampler_t');
 Bins:=Spectrum.Bins;

 Trace('channel_upsampler',[1,Spectrum.Channels,Bins*Frames],Spectrum.Data);
 TraceGrid('channel_upsampler_t',Wave);
 TraceGrid('crosstransformer.input.x',Spectrum);
 TraceGrid('crosstransformer.input.xt',Wave);
 Spectrum:=Tokens(Spectrum);
 Spectrum:=aLayers.LayerNorm(Spectrum,'crosstransformer.norm_in');
 Wave:=aLayers.LayerNorm(Wave,'crosstransformer.norm_in_t');
 TraceTokens('crosstransformer.norm_in',Spectrum);
 TraceTokens('crosstransformer.norm_in_t',Wave);
 HTDemucsAddPositions(Spectrum,Bins,true);
 HTDemucsAddPositions(Wave,1,false);
 TraceTokens('crosstransformer.layers.0.input',Spectrum);
 TraceTokens('crosstransformer.layers_t.0.input',Wave);

 for Layer:=0 to 4 do begin
  Previous:=Spectrum;
  Prefix:='crosstransformer.layers.'+IntToStr(Layer);
  Spectrum:=aLayers.Transformer(Previous,Wave,Prefix,odd(Layer));
  TraceTokens(Prefix,Spectrum);
  Prefix:='crosstransformer.layers_t.'+IntToStr(Layer);
  Wave:=aLayers.Transformer(Wave,Previous,Prefix,odd(Layer));
  TraceTokens(Prefix,Wave);
 end;

 // Restore the frequency grid before the decoder stages.
 Spectrum:=FrequencyGrid(Spectrum,Bins);
 TraceGrid('crosstransformer.output.x',Spectrum);
 TraceGrid('crosstransformer.output.xt',Wave);
 Spectrum:=aLayers.Linear(Spectrum,'channel_downsampler');
 Wave:=aLayers.Linear(Wave,'channel_downsampler_t');

 Trace('channel_downsampler',[1,Spectrum.Channels,Bins*Frames],Spectrum.Data);
 TraceGrid('channel_downsampler_t',Wave);

 // Restore the input extents, then combine the two branches in the waveform domain.
 for Layer:=0 to 3 do begin
  Prefix:='decoder.'+IntToStr(Layer);
  Spectrum:=aLayers.Decode(Spectrum,Saved[3-Layer],Prefix,true,Layer=3,Frames,Pre);
  TraceGrid(Prefix+'.pre',Pre);
  TraceGrid(Prefix,Spectrum);
  Prefix:='tdecoder.'+IntToStr(Layer);
  Wave:=aLayers.Decode(Wave,SavedWave[3-Layer],Prefix,false,Layer=3,Lengths[3-Layer],Pre);
  TraceGrid(Prefix,Wave);
 end;

 // Restore the spectral branch scale before waveform synthesis.
 for Index:=0 to length(Spectrum.Data)-1 do begin
  Spectrum.Data[Index]:=(Spectrum.Data[Index]*Std)+Mean;
 end;

 Trace('mask.input',[1,4,4,HTDemucsBins,Frames],Spectrum.Data);

 if Detailed then begin
  Trace('mask.output',[1,4,2,HTDemucsBins,Frames,2],ComplexView(Spectrum));
 end;

 // Synthesize the spectral branch in the time domain.
 result:=HTDemucsInverseSpectrum(Spectrum.Data,8,SegmentLength);

 if (Wave.Channels<>8) or (length(Wave.Data)<>length(result)) then begin
  raise EArgumentException.Create('Expected four stereo waveform predictions');
 end;

 Trace('ispec',[1,4,2,SegmentLength],result);

 for Index:=0 to length(result)-1 do begin
  Value:=(Wave.Data[Index]*WaveStd)+WaveMean;
  result[Index]:=result[Index]+Value;
 end;

 if assigned(aTrace) then begin
  aTrace(aPrefix+'output',[1,4,2,SegmentLength],result);
 end;

end;

// Draw one repeatable time shift for each model without sharing generator state across callers.
function TPasLLMHTDemucs.Separate(const aAudio:TPasLLMFloatDynamicArray;const aSeed:TPasLLMUInt32):TPasLLMFloatDynamicArray;
var State:TPasLLMUInt32;
    Shifts:TPasLLMHTDemucsShifts;
    Model:TPasLLMSizeInt;
begin

 State:=aSeed;

 if State=0 then begin
  State:=$9e3779b9;
 end;

 // Draw one repeatable time shift per ensemble member.
 for Model:=0 to length(Shifts)-1 do begin
  State:=State xor (State shl 13);
  State:=State xor (State shr 17);
  State:=State xor (State shl 5);
  Shifts[Model]:=(TPasLLMUInt64(State)*(HTDemucsMaxShift+1)) shr 32;
 end;

 result:=Separate(aAudio,Shifts);

end;

// Combine the shifted ensemble predictions into the stereo stems.
function TPasLLMHTDemucs.Separate(const aAudio:TPasLLMFloatDynamicArray;const aShifts:TPasLLMHTDemucsShifts;
                                  const aTrace:TPasLLMHTDemucsTrace):TPasLLMFloatDynamicArray;
var Mono,Mix,Chunk,Prediction,Output,Envelope,Window:TPasLLMFloatDynamicArray;
    Totals:array[0..HTDemucsStemCount-1] of TPasLLMFloat;
    Layers:TPasLLMDemucsLayers;
    Samples,Model,Stem,Channel,Index,Offset,Shift,ShiftedLength,ChunkLength,Center,Start,SegmentIndex,
    First,Last,Position,Source,Destination:TPasLLMSizeInt;
    Mean,Std,Scale:TPasLLMFloat;
    Prefix:string;
begin

 result:=nil;
 Samples:=length(aAudio) div 2;

 if ((Samples<1) or odd(length(aAudio))) or (Samples>((high(TPasLLMSizeInt) div (8*SizeOf(TPasLLMFloat)))-HTDemucsMaxShift)) then begin
  raise EArgumentException.Create('Expected nonempty planar stereo audio');
 end;

 // Check each supplied time shift against the available padding.
 for Model:=0 to HTDemucsStemCount-1 do begin
  if (aShifts[Model]<0) or (aShifts[Model]>HTDemucsMaxShift) then begin
   raise EArgumentException.Create('HTDemucs shift outside the half-second window');
  end;
 end;

 // Use the sample deviation of the mono mix for the recording-level normalization.
 SetLength(Mono,Samples);

 for Index:=0 to Samples-1 do begin
  Mono[Index]:=(aAudio[Index]+aAudio[Samples+Index])*0.5;
 end;

 if Samples=1 then begin
  Mean:=Mono[0];
  Std:=0.0;
 end else begin
  HTDemucsMoments(Mono,Mean,Std);
 end;

 // Add the normalization epsilon before scaling the input.
 Std:=Std+AudioEpsilon;
 SetLength(Mix,length(aAudio));

 for Index:=0 to length(Mix)-1 do begin
  Mix[Index]:=(aAudio[Index]-Mean)/Std;
 end;

 if assigned(aTrace) then begin
  aTrace('mix',[2,Samples],aAudio);
  aTrace('mix_normalized',[1,2,Samples],Mix);
 end;

 SetLength(Window,SegmentLength);

 for Index:=0 to SegmentLength-1 do begin
  Window[Index]:=TPasLLMFloat(min(Index+1,SegmentLength-Index))/(SegmentLength div 2);
 end;

 SetLength(result,8*Samples);
 FillChar(Totals,SizeOf(Totals),0);
 SetLength(Chunk,2*SegmentLength);
 SetLength(Output,length(result));
 SetLength(Envelope,Samples);

 // Center partial segments in their original context and remove the model shift after overlap-add.
 for Model:=0 to HTDemucsStemCount-1 do begin

  Layers:=CreateLayers((fDirectory+fModels[Model])+'.safetensors',Model);

  try

   Prefix:=('models.'+IntToStr(Model))+'.';
   Shift:=HTDemucsMaxShift-aShifts[Model];
   ShiftedLength:=Samples+Shift;
   FillChar(Output[0],length(Output)*SizeOf(TPasLLMFloat),0);
   FillChar(Envelope[0],Samples*SizeOf(TPasLLMFloat),0);
   Offset:=0;
   SegmentIndex:=0;

   while Offset<ShiftedLength do begin

    ChunkLength:=min(SegmentLength,ShiftedLength-Offset);
    Center:=(SegmentLength-ChunkLength) div 2;
    Start:=(Offset-Shift)-Center;
    First:=max(0,-Start);
    Last:=min(SegmentLength,Samples-Start);
    FillChar(Chunk[0],length(Chunk)*SizeOf(TPasLLMFloat),0);

    for Channel:=0 to 1 do begin
     if First<Last then begin
      Move(Mix[((Channel*Samples)+Start)+First],Chunk[(Channel*SegmentLength)+First],(Last-First)*SizeOf(TPasLLMFloat));
     end;
    end;

    Prediction:=Segment(Layers,Chunk,((Prefix+'segment.')+IntToStr(SegmentIndex))+'.',aTrace,(Model=0) and (SegmentIndex=0));
    First:=max(0,Shift-Offset);

    for Index:=First to ChunkLength-1 do begin
     Position:=(Offset-Shift)+Index;
     Envelope[Position]:=Envelope[Position]+Window[Index];
    end;

    // Overlap-add the valid part of each stereo stem.
    for Channel:=0 to 7 do begin

     Source:=(Channel*SegmentLength)+Center;
     Destination:=((Channel*Samples)+Offset)-Shift;

     for Index:=First to ChunkLength-1 do begin
      Position:=Destination+Index;
      Output[Position]:=Output[Position]+(Window[Index]*Prediction[Source+Index]);
     end;

    end;

    inc(Offset,SegmentStride);
    inc(SegmentIndex);

   end;

   // Accumulate the separated stems with this model's bag weights.
   for Stem:=0 to HTDemucsStemCount-1 do begin

    Scale:=fBagWeights[Model,Stem];
    Totals[Stem]:=Totals[Stem]+Scale;

    for Channel:=0 to 1 do begin

     Start:=((Stem*2)+Channel)*Samples;

     for Index:=0 to Samples-1 do begin
      Position:=Start+Index;
      Output[Position]:=Output[Position]/Envelope[Index];
      result[Position]:=result[Position]+(Output[Position]*Scale);
     end;

    end;

   end;

   if assigned(aTrace) then begin
    aTrace(Prefix+'output',[1,4,2,Samples],Output);
   end;

  finally
   FreeAndNil(Layers);
  end;

 end;

 // Normalize each stem by its accumulated bag weight.
 for Stem:=0 to HTDemucsStemCount-1 do begin
  Start:=(Stem*2)*Samples;

  for Index:=Start to (Start+(2*Samples))-1 do begin
   result[Index]:=result[Index]/Totals[Stem];
  end;
 end;

 if assigned(aTrace) then begin
  aTrace('bag.output',[1,4,2,Samples],result);
 end;

 // Restore the input level on the final stereo stems.
 for Index:=0 to length(result)-1 do begin
  result[Index]:=(result[Index]*Std)+Mean;
 end;

end;

end.
